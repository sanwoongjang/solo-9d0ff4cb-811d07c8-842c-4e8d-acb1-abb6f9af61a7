"""核心单元测试：队列满、暂停/恢复、换轮封存、在途旧副本。"""
from __future__ import annotations

import threading
import time
import unittest

from app.collector import CaptureHub, MirrorQueue


def push(hub: CaptureHub, rnd, start: int, count: int) -> None:
    for i in range(start, start + count):
        hub.record_business(round_token=rnd.token, source_port=rnd.source_port,
                            business_id=i, sample_id=1, seq=i, payload_len=8)
        hub.accept_mirror(round_token=rnd.token, source_port=rnd.source_port,
                          business_id=i, sample_id=1, seq=i, payload_len=8)


class QueueTests(unittest.TestCase):
    def test_offer_never_blocks_and_rejects_when_full(self):
        q = MirrorQueue(capacity=2)
        q.open_round(1)
        from app.collector import Mirror
        m = lambda i: Mirror(round_id=1, business_id=i,
                             sample_id=1, seq=i, payload_len=1,
                             enqueued_at=time.time())
        self.assertTrue(q.offer(m(1)))
        self.assertTrue(q.offer(m(2)))
        self.assertFalse(q.offer(m(3)))
        self.assertEqual(q.depth(1), 2)
        self.assertEqual([x.business_id for x in q.drain_round(1)], [1, 2])
        self.assertEqual(q.depth(1), 0)

    def test_offer_to_unknown_round_discards(self):
        q = MirrorQueue(capacity=2)
        from app.collector import Mirror
        m = Mirror(round_id=99, business_id=1, sample_id=1,
                   seq=0, payload_len=1, enqueued_at=time.time())
        self.assertFalse(q.offer(m))

    def test_inflight_copies_keep_holding_capacity(self):
        # 已出队未记下的副本仍占容量：处理慢/暂停都不会让占用超限。
        q = MirrorQueue(capacity=2)
        q.open_round(1)
        from app.collector import Mirror
        m = lambda i: Mirror(round_id=1, business_id=i, sample_id=1,
                             seq=i, payload_len=1, enqueued_at=time.time())
        self.assertTrue(q.offer(m(1)))
        self.assertTrue(q.offer(m(2)))
        batch = q.pop_round(1, 1)
        self.assertEqual(len(batch), 1)
        # 出队一份后，桶内 1 + 在途 1 = 2，容量仍打满。
        self.assertEqual(q.queued_depth(1), 1)
        self.assertEqual(q.inflight_depth(1), 1)
        self.assertEqual(q.depth(1), 2)
        self.assertFalse(q.offer(m(3)), "在途副本未计入容量导致超限")
        # 提交结算后在途占用释放，新副本才能入队。
        q.release_inflight(1, batch)
        self.assertEqual(q.inflight_depth(1), 0)
        self.assertEqual(q.depth(1), 1)
        self.assertTrue(q.offer(m(3)))

    def test_pause_push_front_never_exceeds_capacity(self):
        # 暂停把在途副本放回队首：只是状态迁移，总占用不变。
        q = MirrorQueue(capacity=1)
        q.open_round(1)
        from app.collector import Mirror
        m = Mirror(round_id=1, business_id=1, sample_id=1, seq=0,
                   payload_len=1, enqueued_at=time.time())
        self.assertTrue(q.offer(m))
        batch = q.pop_round(1, 1)
        self.assertEqual(q.depth(1), 1)
        q.push_front(1, batch)
        self.assertEqual(q.queued_depth(1), 1)
        self.assertEqual(q.inflight_depth(1), 0)
        self.assertEqual(q.depth(1), 1, "暂停放回后占用超过容量")
        self.assertFalse(q.offer(Mirror(
            round_id=1, business_id=2, sample_id=1, seq=1, payload_len=1,
            enqueued_at=time.time())))


class HubTests(unittest.TestCase):
    def test_queue_full_drops_copies_and_counts_reason(self):
        hub = CaptureHub(capacity=3, batch_size=1)
        rnd = hub.start_round(40000)
        push(hub, rnd, 1, 10)
        while hub.worker_step():
            pass
        hub.start_round(40000)
        detail = hub.round_detail(rnd.id)
        self.assertEqual(detail["business_received"], 10)
        self.assertEqual(detail["caught"], 3)
        self.assertEqual(detail["missed_total"], 7)
        self.assertEqual(detail["missed_by_reason"]["queue_full"], 7)
        self.assertEqual(detail["dropped_full"], 7)

    def test_business_path_does_not_depend_on_worker(self):
        hub = CaptureHub(capacity=1)
        rnd = hub.start_round(40000)
        t0 = time.perf_counter()
        push(hub, rnd, 1, 50)
        elapsed = time.perf_counter() - t0
        self.assertLess(elapsed, 0.5, "镜像入队阻塞了业务路径")
        self.assertEqual(len(hub.round_by_id(rnd.id).receipts), 50)

    def test_pause_blocks_reads_then_resume(self):
        hub = CaptureHub(capacity=16)
        rnd = hub.start_round(40000)
        hub.set_paused(True)
        push(hub, rnd, 1, 5)
        for _ in range(5):
            self.assertEqual(hub.worker_step(), 0)
        self.assertEqual(hub.caught_ids(rnd.id), set())
        hub.set_paused(False)
        while hub.worker_step():
            pass
        self.assertEqual(len(hub.caught_ids(rnd.id)), 5)

    def test_inflight_occupancy_blocks_new_offers_while_processing(self):
        # 慢抓包端：出队未记下期间，容量被在途副本占住，新副本立即丢弃，
        # 任何时刻已收下未记下的副本数都不超过容量（不再出现 2/1）。
        hub = CaptureHub(capacity=1, batch_size=1)
        rnd = hub.start_round(40000)
        push(hub, rnd, 1, 1)
        inflight = hub.queue.pop_round(rnd.id, 1)
        self.assertEqual(hub.queue_depth(), 1)
        # 第二份副本到达：业务照常登记，镜像因容量被在途占满而丢弃。
        hub.record_business(round_token=rnd.token, source_port=40000,
                            business_id=2, sample_id=1, seq=1, payload_len=8)
        self.assertEqual(hub.accept_mirror(
            round_token=rnd.token, source_port=40000, business_id=2,
            sample_id=1, seq=1, payload_len=8), "full")
        self.assertEqual(hub.queue_depth(), 1)
        # 暂停再放回：占用仍然不超过容量。
        hub.set_paused(True)
        hub.queue.push_front(rnd.id, inflight)
        self.assertEqual(hub.queue_depth(), 1)
        # 恢复后按入队顺序只记下第一份；第二份按编号可查“镜像队列满”。
        hub.set_paused(False)
        while hub.worker_step():
            pass
        self.assertEqual(hub.caught_ids(rnd.id), {1})
        entry = hub.lookup_many([2])[2]["rounds"][0]
        self.assertFalse(entry["caught"])
        self.assertEqual(entry["reason"], "queue_full")

    def test_slow_worker_never_overruns_capacity_under_bursts(self):
        # 并发突发 + 慢处理：全程占用 <= 容量，守恒且满员即丢。
        hub = CaptureHub(capacity=4, batch_size=1, capture_delay_ms=2)
        rnd = hub.start_round(40000)
        hub.start_worker()
        try:
            def producer():
                push(hub, rnd, 1, 60)

            t = threading.Thread(target=producer)
            t.start()
            t.join()
            self.assertTrue(hub.wait_until(
                lambda: len(rnd.dropped_full) > 0, timeout=2.0))
        finally:
            hub.stop_worker()
        r = hub.round_by_id(rnd.id)
        # 已收下未记下 = 桶内 + 在途，任何时刻都受容量约束。
        self.assertLessEqual(hub.queue_depth(), 4)
        self.assertEqual(hub.queue.queued_depth(rnd.id)
                         + hub.queue.inflight_depth(rnd.id),
                         hub.queue_depth())
        # 守恒：镜像投递总数 = 入队成功（已抓 + 仍未记下）+ 满员丢弃。
        self.assertEqual(r.offered,
                         len(r.caught) + hub.queue_depth()
                         + len(r.dropped_full))
        # 容量只有 4，60 份突发必然有副本因满员被丢弃。
        self.assertGreater(len(r.dropped_full), 0)

    def test_seal_distinguishes_inflight_from_queued_leftovers(self):
        # 封存时区分：仍在桶内的副本 vs 已出队正在处理的副本。
        hub = CaptureHub(capacity=16, batch_size=1)
        rnd = hub.start_round(40000)
        push(hub, rnd, 1, 4)
        inflight = hub.queue.pop_round(rnd.id, 1)  # 1 份处理中
        self.assertEqual(len(inflight), 1)
        inflight_id = inflight[0].business_id
        hub.start_round(40000)  # 封存旧轮
        detail = hub.round_detail(rnd.id)
        self.assertEqual(detail["leftover"], 3)
        self.assertEqual(detail["inflight"], 1)
        reasons = detail["missed_by_reason"]
        self.assertEqual(reasons["leftover_in_queue"], 3)
        self.assertEqual(reasons["inflight_not_recorded"], 1)
        self.assertEqual(reasons["queue_full"], 0)
        # 迟到提交：不改封存快照，计 hub 级在途旧副本。
        frozen = dict(detail)
        hub.apply_catches(inflight)
        self.assertEqual(hub.round_detail(rnd.id), frozen)
        self.assertEqual(hub.snapshot()["late_copy_drops"], 1)
        entry = hub.lookup_many([inflight_id])[inflight_id]["rounds"][0]
        self.assertEqual(entry["reason"], "inflight_not_recorded")

    def test_seal_counts_matched_but_unrecorded_as_missed(self):
        hub = CaptureHub(capacity=16, batch_size=1)
        rnd = hub.start_round(40000)
        push(hub, rnd, 1, 4)
        hub.worker_step()  # 只记下一条，其余留在队列
        caught_before = len(hub.caught_ids(rnd.id))
        self.assertEqual(caught_before, 1)
        hub.start_round(40000)
        detail = hub.round_detail(rnd.id)
        self.assertEqual(detail["caught"], caught_before)
        self.assertEqual(detail["missed_total"], 4 - caught_before)
        # 已匹配但没记下的，原因不是 queue_full
        self.assertEqual(detail["missed_by_reason"]["queue_full"], 0)
        self.assertGreater(detail["missed_by_reason"]["leftover_in_queue"]
                           + detail["missed_by_reason"]["sealed_not_recorded"],
                           0)

    def test_inflight_old_copy_cannot_change_seal_or_new_round(self):
        hub = CaptureHub(capacity=16)
        rnd = hub.start_round(40000)
        push(hub, rnd, 1, 4)
        # 模拟抓包线程已出队一份，但尚未提交
        inflight = hub.queue.pop_round(rnd.id, 1)
        self.assertEqual(len(inflight), 1)
        rnd2 = hub.start_round(40000)
        frozen = dict(hub.round_detail(rnd.id))
        hub.apply_catches(inflight)  # 在途旧副本晚到
        self.assertEqual(hub.round_detail(rnd.id), frozen,
                         "在途旧副本改动了封存结果")
        self.assertEqual(hub.caught_ids(rnd2.id), set(),
                         "在途旧副本进入了新轮")
        self.assertEqual(hub.snapshot()["late_copy_drops"], 1)

    def test_late_mirror_after_seal_is_rejected(self):
        hub = CaptureHub(capacity=16)
        rnd = hub.start_round(40000)
        push(hub, rnd, 1, 2)
        while hub.worker_step():
            pass
        hub.start_round(40000)
        frozen = dict(hub.round_detail(rnd.id))
        outcome = hub.accept_mirror(round_token=rnd.token, source_port=40000,
                                    business_id=99, sample_id=1, seq=99,
                                    payload_len=8)
        self.assertEqual(outcome, "late")
        self.assertEqual(hub.round_detail(rnd.id), frozen)
        self.assertEqual(hub.queue_depth(), 0)

    def test_source_port_filter(self):
        hub = CaptureHub(capacity=16)
        rnd = hub.start_round(40000)
        hub.record_business(round_token=rnd.token, source_port=40001,
                            business_id=1, sample_id=1, seq=0, payload_len=1)
        self.assertEqual(hub.accept_mirror(
            round_token=rnd.token, source_port=40001, business_id=1,
            sample_id=1, seq=0, payload_len=1), "mismatch")
        self.assertEqual(len(hub.round_by_id(rnd.id).receipts), 0)
        self.assertEqual(hub.round_by_id(rnd.id).port_mismatch, 2)

    def test_unknown_token_discarded(self):
        hub = CaptureHub(capacity=16)
        hub.start_round(40000)
        self.assertEqual(hub.accept_mirror(
            round_token=123456789, source_port=40000, business_id=1,
            sample_id=1, seq=0, payload_len=1), "unknown")
        self.assertEqual(hub.snapshot()["unknown_mirror_drops"], 1)

    def test_concurrent_business_and_round_switch(self):
        hub = CaptureHub(capacity=64)
        rnd = hub.start_round(40000)
        stop = threading.Event()

        def producer(base: int):
            i = 0
            while not stop.is_set():
                hub.record_business(round_token=rnd.token,
                                    source_port=40000,
                                    business_id=base + i, sample_id=1,
                                    seq=i, payload_len=4)
                hub.accept_mirror(round_token=rnd.token,
                                  source_port=40000,
                                  business_id=base + i, sample_id=1,
                                  seq=i, payload_len=4)
                i += 1
                if i >= 200:
                    return

        threads = [threading.Thread(target=producer, args=(b,))
                   for b in (0, 1000, 2000)]
        for t in threads:
            t.start()
        time.sleep(0.01)
        hub.stop_worker()
        rnd2 = hub.start_round(40000)
        for t in threads:
            t.join()
        detail = hub.round_detail(rnd.id)
        # 守恒：封存时业务已收 = 已抓到 + 漏抓
        self.assertEqual(detail["caught"] + detail["missed_total"],
                         detail["business_received"])
        # 换轮后旧副本不会出现在新轮
        self.assertEqual(hub.caught_ids(rnd2.id), set())


if __name__ == "__main__":
    unittest.main()

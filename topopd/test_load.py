import unittest
import asyncio
from routing.load_router import Router


class TestLoad(unittest.IsolatedAsyncioTestCase):
    def test_round_robin(self):
        r = Router("rr")
        self.assertEqual([r.reserve(i, i+1)[:2] for i in range(15)],
                         [(i%3, 3+i%5) for i in range(15)])

    def test_tokens_and_ties(self):
        r = Router("load")
        for i, size in enumerate([8192, 128, 4096]):
            self.assertEqual(r.reserve(i, size)[:2], (i, i+3))
        p, d, snap = r.reserve(3, 64)
        self.assertEqual((p, d), (1, 6))
        self.assertEqual(snap['p_before'], [8192, 128, 4096])
        self.assertEqual(snap['d_before'], [1,1,1,0,0])

    async def test_release(self):
        r = Router("load")
        p, d, _ = r.reserve(0, 8192)
        await r.track(p, 8192, asyncio.sleep(0))
        self.assertEqual(sum(r.p), 0)
        self.assertEqual(sum(r.d), 1)
        async def fail():
            raise TimeoutError()
        with self.assertRaises(TimeoutError):
            await r.track(d, 8192, fail())
        self.assertEqual(sum(r.d), 0)

    async def test_cancel_in_flight(self):
        r = Router("load")
        p, d, _ = r.reserve(0, 512)
        tasks = [asyncio.create_task(r.track(c, 512, asyncio.sleep(10))) for c in (p,d)]
        await asyncio.sleep(0)
        for task in tasks:
            task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)
        self.assertFalse(any(r.p+r.d))

if __name__ == "__main__":
    unittest.main()

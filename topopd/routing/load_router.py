"""Single event-loop dispatcher. Each stage owns one router."""
class Router:
    def __init__(self, policy):
        if policy not in ('rr', 'load'):
            raise ValueError(policy)
        self.policy = policy
        self.p = [0]*3
        self.d = [0]*5
        self.pc = self.dc = 0

    @staticmethod
    def pick(load, cursor):
        return min(range(len(load)), key=lambda j: (load[j], (j-cursor)%len(load)))

    def reserve(self, i, size):
        if self.policy == 'rr':
            p, d = i%3, i%5
        else:
            p = self.pick(self.p, self.pc)
            d = self.pick(self.d, self.dc)
        snapshot = dict(p_before=self.p.copy(), d_before=self.d.copy())
        self.pc, self.dc = (p+1)%3, (d+1)%5
        self.p[p] += size
        self.d[d] += 1
        return p, d+3, snapshot

    async def track(self, card, size, operation):
        try:
            return await operation
        finally:
            if card < 3:
                self.p[card] -= size
            else:
                self.d[card-3] -= 1

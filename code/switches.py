from itertools import product

def rule(a, b, c):
    return b, a, a or c              # A copies B, B copies A, C is on if A or C is on

seen = {}
for start in product((0, 1), repeat=3):
    path, state = [], start
    while state not in path:         # go on until a state comes back
        path.append(state)
        state = tuple(int(v) for v in rule(*state))
    cycle = path[path.index(state):]
    seen.setdefault(frozenset(cycle), []).append(start)

for cycle, basin in seen.items():
    print("attractor", sorted(cycle), " reached from", len(basin), "states")

#!/usr/bin/env python3
"""Maze shortest path: fewest moves from S to E, or -1, per maze.

The input file holds several mazes separated by one empty line; each
maze is a rectangle of '#', '.', 'S' and 'E' characters.  The answer
is one integer per maze, in file order.  A test holds up to about
320,000 cells in all, and CPU time is the score (Python 3.13,
standard library only), so the solver picks its search per maze:

  * Layout: a maze keeps its raw byte layout, newline included, so
    the row stride is C + 1 and the four neighbours of cell x are
    x-1, x+1, x-stride and x+stride.  bytes.translate (one C pass)
    rewrites walls and newlines to 1 and open cells to 0; a padding
    row of 1s above and below means no bounds checks are needed in
    any search loop -- a step off the left edge lands on a newline,
    a step off the top or bottom lands in the padding.  S and E are
    located with bytes.find before the rewrite, and the wall count
    (bytes.count, also C) gives the open fraction that drives the
    choice below.

  * Open mazes (at least ~72% open cells: open grids, pillar
    lattices, rooms, sparse random walls) are solved with A* using
    the Manhattan distance to E as the estimate.  There the estimate
    is nearly exact, so A* walks almost straight to E and expands a
    tiny fraction of the cells a breadth-first search would.  Its
    priority queue is a list of buckets indexed by f = g + h: a step
    changes f by 0 or +2, so buckets are processed in order and each
    bucket is a plain stack (deepest cell first, which is what makes
    A* commit to a route instead of spreading over the whole
    equal-f diamond).  No heap, no per-cell function calls; row and
    column distances to E are precomputed lists, and each stack entry
    packs cell, row and column into one int.
    A* has one bad case: a mostly-open maze with no path (a full
    wall line, E sealed in a rectangle), where it would expand the
    whole reachable side at A* prices.  So expansions are capped at
    a small fraction of the cells; past the cap the maze is handed to
    the plain breadth-first search below.  The wasted work is then
    bounded by roughly a quarter of what that search costs anyway,
    while the open mazes A* is good at finish far below the cap.

  * Everything else (perfect and looped mazes, dense random walls,
    corridors) is solved with a bidirectional breadth-first search:
    frontiers grow a level at a time from S and from E, always
    expanding the smaller frontier, over the bytearray grid where
    visited cells are marked 2 (from S) or 3 (from E), so one byte
    test per neighbour covers wall, visited and meeting the other
    side.  When an expansion steps onto a cell the other side has
    visited, the two level counts sum to the shortest length.  On
    the practice test this beats one-directional BFS by about 15%,
    and by more on large looped mazes.

  * The fallback after an aborted A* is one-directional BFS a level
    at a time (frontier as a list of cell indices, visited cells
    overwritten with 1): it explores only S's side, which is the
    cheap side when there is no path.

I/O contract: the grader puts one case file in the input directory
(MAKEFUN_INPUT_DIR, default /input) and reads the answers from the
output directory (MAKEFUN_OUTPUT_DIR, default /output) under the same
name with .in replaced by .out.  stdin is closed and stdout unread.
"""

import os

# Translate table: '#' and '\n' become 1 (wall), everything else 0.
_TABLE = bytes(1 if b in (10, 35) else 0 for b in range(256))


def _prepare(chunk):
    """Maze bytes -> (grid bytearray, stride, start, target, cells)."""
    nl = chunk.find(b"\n")
    cols = nl if nl >= 0 else len(chunk)
    stride = cols + 1
    start = chunk.find(b"S") + stride
    target = chunk.find(b"E") + stride
    pad = b"\x01" * stride
    grid = bytearray(pad + chunk.translate(_TABLE) + pad + b"\x01")
    rows = (len(chunk) + 1) // stride
    return grid, stride, start, target, rows * cols


def _bfs(grid, stride, start, target):
    """One-directional breadth-first search; -1 when unreachable."""
    grid[start] = 1
    frontier = [start]
    dist = 0
    g = grid
    while frontier:
        dist += 1
        nxt = []
        append = nxt.append
        for x in frontier:
            y = x - 1
            if not g[y]:
                if y == target:
                    return dist
                g[y] = 1
                append(y)
            y = x + 1
            if not g[y]:
                if y == target:
                    return dist
                g[y] = 1
                append(y)
            y = x - stride
            if not g[y]:
                if y == target:
                    return dist
                g[y] = 1
                append(y)
            y = x + stride
            if not g[y]:
                if y == target:
                    return dist
                g[y] = 1
                append(y)
        frontier = nxt
    return -1


def _bidirectional(grid, stride, start, target):
    """Bidirectional BFS, smaller frontier first; -1 if unreachable."""
    g = grid
    g[start] = 2
    g[target] = 3
    front_a = [start]
    front_b = [target]
    level_a = 0
    level_b = 0
    while front_a and front_b:
        if len(front_a) <= len(front_b):
            level_a += 1
            nxt = []
            append = nxt.append
            for x in front_a:
                y = x - 1
                c = g[y]
                if not c:
                    g[y] = 2
                    append(y)
                elif c == 3:
                    return level_a + level_b
                y = x + 1
                c = g[y]
                if not c:
                    g[y] = 2
                    append(y)
                elif c == 3:
                    return level_a + level_b
                y = x - stride
                c = g[y]
                if not c:
                    g[y] = 2
                    append(y)
                elif c == 3:
                    return level_a + level_b
                y = x + stride
                c = g[y]
                if not c:
                    g[y] = 2
                    append(y)
                elif c == 3:
                    return level_a + level_b
            front_a = nxt
        else:
            level_b += 1
            nxt = []
            append = nxt.append
            for x in front_b:
                y = x - 1
                c = g[y]
                if not c:
                    g[y] = 3
                    append(y)
                elif c == 2:
                    return level_a + level_b
                y = x + 1
                c = g[y]
                if not c:
                    g[y] = 3
                    append(y)
                elif c == 2:
                    return level_a + level_b
                y = x - stride
                c = g[y]
                if not c:
                    g[y] = 3
                    append(y)
                elif c == 2:
                    return level_a + level_b
                y = x + stride
                c = g[y]
                if not c:
                    g[y] = 3
                    append(y)
                elif c == 2:
                    return level_a + level_b
            front_b = nxt
    return -1


def _astar(grid, stride, start, target, cap):
    """Bucket-queue A*; None when the expansion cap is exceeded."""
    g = grid
    rows = len(g) // stride
    t_row, t_col = divmod(target, stride)
    s_row, s_col = divmod(start, stride)
    row_dist = [abs(r - t_row) for r in range(rows + 1)]
    col_dist = [abs(c - t_col) for c in range(stride + 1)]
    h0 = row_dist[s_row] + col_dist[s_col]
    gscore = [-1] * len(g)
    gscore[start] = 0
    g[start] = 1
    # Bucket i holds cells with f = h0 + 2*i; a step changes f by
    # 0 or +2, so buckets drain in order.  Entries pack cell, row
    # and column (each under 2048: at most 2000 rows/columns).
    buckets = [[(start << 22) | (s_row << 11) | s_col]]
    index = 0
    expansions = 0
    while index < len(buckets):
        bucket = buckets[index]
        while bucket:
            entry = bucket.pop()
            x = entry >> 22
            if x == target:
                return gscore[x]
            if g[x] == 2:  # already expanded via a cheaper entry
                continue
            g[x] = 2
            expansions += 1
            if expansions > cap:
                return None
            r = (entry >> 11) & 2047
            c = entry & 2047
            nd = gscore[x] + 1
            row_h = row_dist[r]
            y = x - 1
            if g[y] != 1 and (gscore[y] < 0 or nd < gscore[y]):
                gscore[y] = nd
                slot = (nd + row_h + col_dist[c - 1] - h0) // 2
                while slot >= len(buckets):
                    buckets.append([])
                buckets[slot].append((y << 22) | (r << 11) | (c - 1))
            y = x + 1
            if g[y] != 1 and (gscore[y] < 0 or nd < gscore[y]):
                gscore[y] = nd
                slot = (nd + row_h + col_dist[c + 1] - h0) // 2
                while slot >= len(buckets):
                    buckets.append([])
                buckets[slot].append((y << 22) | (r << 11) | (c + 1))
            y = x - stride
            if g[y] != 1 and (gscore[y] < 0 or nd < gscore[y]):
                gscore[y] = nd
                slot = (nd + row_dist[r - 1] + col_dist[c] - h0) // 2
                while slot >= len(buckets):
                    buckets.append([])
                buckets[slot].append((y << 22) | ((r - 1) << 11) | c)
            y = x + stride
            if g[y] != 1 and (gscore[y] < 0 or nd < gscore[y]):
                gscore[y] = nd
                slot = (nd + row_dist[r + 1] + col_dist[c] - h0) // 2
                while slot >= len(buckets):
                    buckets.append([])
                buckets[slot].append((y << 22) | ((r + 1) << 11) | c)
        index += 1
    return -1


def solve_maze(chunk):
    """One maze as raw bytes (rows joined by '\\n') -> shortest length."""
    grid, stride, start, target, cells = _prepare(chunk)
    walls = chunk.count(35)
    open_cells = cells - walls
    if cells >= 3000 and open_cells >= cells * 0.72:
        # A nearly wall-free maze that A* cannot finish quickly is
        # almost certainly the no-path kind (a wall line or a sealed
        # exit), so its cap is tighter; with scattered walls A* may
        # legitimately expand more cells on its way through.
        cap = cells // 25 if open_cells >= cells * 0.97 else cells // 8
        result = _astar(grid, stride, start, target, max(2000, cap))
        if result is not None:
            return result
        # A* gave up: likely no path or a long detour.  The grid is
        # marked up, so rebuild it for the one-directional search.
        grid, stride, start, target, cells = _prepare(chunk)
        return _bfs(grid, stride, start, target)
    return _bidirectional(grid, stride, start, target)


def solve(data):
    """Raw input bytes -> answer text, one integer per maze."""
    if data.endswith(b"\n"):
        data = data[:-1]
    return "\n".join(str(solve_maze(chunk))
                     for chunk in data.split(b"\n\n")) + "\n"


def main():
    in_dir = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
    out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
    name = os.listdir(in_dir)[0]
    with open(os.path.join(in_dir, name), "rb") as fh:
        data = fh.read()
    result = solve(data)
    out_name = name[:-3] + ".out" if name.endswith(".in") else name + ".out"
    with open(os.path.join(out_dir, out_name), "w") as fh:
        fh.write(result)


if __name__ == "__main__":
    main()

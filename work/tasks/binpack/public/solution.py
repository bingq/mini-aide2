def pack(sizes, capacity, time_limit):
    """First fit in the given order."""
    bins, loads = [], []
    for i, s in enumerate(sizes):
        for b in range(len(bins)):
            if loads[b] + s <= capacity + 1e-12:
                bins[b].append(i); loads[b] += s
                break
        else:
            bins.append([i]); loads.append(s)
    return bins

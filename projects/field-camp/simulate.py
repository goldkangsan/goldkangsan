"""Replay the 2023 FIELD CAMP order-up-to policies for the Saudi supply route."""
import csv
import sys
from statistics import mean

import numpy as np


# Five days per period. Prices change every six periods.
# Inputs follow the competition notebook. Slides 31 and 33 use other prices.
PERIODS = 25
DEMAND = 7
INITIAL_STOCK = 100
SCENARIOS = {
    "before": ((65.28, 65.68, 69.02, 73.06, 74.97), 0.5, 8),
    "after": ((105.96, 109.02, 112.05, 119.90, 114.38), 1.5, 10),
}
POLICIES = [(44, 91), (51, 98)]


def simulate(scenario, policy, seed):
    """Return total cost, shortage periods and the orders placed in one run."""
    prices, lead_sd, holding_rate = SCENARIOS[scenario]
    threshold, target = policy
    # Reproduce the legacy notebook's np.random.seed and np.random.normal.
    rng = np.random.RandomState(seed)
    stock = INITIAL_STOCK
    pending = []
    orders = {}
    cost = 0.0
    shortage_periods = 0

    for period in range(PERIODS):
        price = prices[period // 6]
        arrivals = sum(qty for due, qty in pending if due <= period)
        stock += arrivals
        pending = [(due, qty) for due, qty in pending if due > period]

        position = stock + sum(qty for _, qty in pending)
        if position <= threshold:
            quantity = target - position
            orders[period] = quantity
            cost += price * quantity
            due = int(period + rng.normal(6, lead_sd)) + 1
            pending.append((due, quantity))

        # The original simulator bills stock before subtracting this period's demand.
        if stock < 0:
            cost += -stock * 3 * price
            shortage_periods += 1
        else:
            cost += stock * holding_rate
        stock -= DEMAND

    return cost, shortage_periods, orders


def summary():
    for scenario in SCENARIOS:
        for policy in POLICIES:
            trials = [simulate(scenario, policy, seed) for seed in range(1000)]
            costs, shortages, _ = zip(*trials)
            yield [
                scenario, *policy, len(trials), f"{mean(costs):.2f}",
                sum(n > 0 for n in shortages), f"{mean(shortages):.3f}",
            ]


if __name__ == "__main__":
    writer = csv.writer(sys.stdout, lineterminator="\n")
    writer.writerow(["scenario", "R", "S", "runs", "mean_cost",
                     "runs_with_shortage", "mean_shortage_periods"])
    writer.writerows(summary())

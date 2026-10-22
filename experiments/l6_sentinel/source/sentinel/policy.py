"""Predeclared exposure policy; no model or training implementation."""
import math
SHORT = 29_791_797
LONG = 63_172_593
CADENCE = 90 * 60
SAVE_SECONDS = 199.20
LOAD_SECONDS = 148.21

def milestones(horizon):
    if horizon not in (SHORT, LONG):
        raise ValueError('Unapproved horizon')
    return [v for v in (1_000_000,3_000_000,6_000_000,12_000_000,20_000_000,SHORT,
                        40_000_000,50_000_000,LONG) if v <= horizon]

def select_budget(benchmark, available_hours):
    """1.25x measured training time, explicit operational costs and benchmark cost."""
    if not 0 < available_hours <= 30:
        raise ValueError('Set actual remaining weekly GPU hours, at most 30')
    if benchmark['refills'] < 4 or benchmark['optimizer_steps'] < 5000:
        raise ValueError('Insufficient refill/step coverage: NO-GO')
    rate = benchmark['vectors'] / benchmark['training_seconds']
    if not math.isfinite(rate) or rate <= 0:
        raise ValueError('Invalid throughput')
    estimates = {}
    for horizon in (SHORT, LONG):
        training = math.ceil(horizon / 32) * 32 / rate * 1.25
        saves = math.ceil(training / CADENCE) + 1
        # Assume up to one session restart per nine training hours.
        restarts = math.ceil(training / (9*3600))
        overhead = (saves * SAVE_SECONDS + restarts * LOAD_SECONDS
                    + (restarts+1)*benchmark['setup_seconds']
                    + len(milestones(horizon))*benchmark['evaluation_seconds']
                    + benchmark['total_seconds'] + 1800)
        estimates[str(horizon)] = (training + overhead) / 3600
    chosen = next((h for h in (LONG, SHORT) if estimates[str(h)] <= available_hours), None)
    return dict(status='GO' if chosen else 'NO-GO', horizon=chosen,
                vectors_per_second=rate, estimated_gpu_hours=estimates,
                available_gpu_hours=available_hours, safety_factor=1.25,
                setup_reserve_seconds=1800,
                reason=('Larger fixed horizon feasible; schedules fixed from the start' if chosen==LONG else
                        'Larger horizon exceeds remaining quota; smaller fixed horizon feasible' if chosen else
                        'Neither horizon fits remaining quota; no training plan committed'))

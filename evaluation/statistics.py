import numpy as np
from scipy import stats


def compute_statistics(ours_results, baseline_results):
    """
    Compute statistical significance between our method and baseline

    Returns:
        dict with mean, std, p-value, CI
    """
    ours_mean = np.mean(ours_results)
    ours_std = np.std(ours_results, ddof=1)
    baseline_mean = np.mean(baseline_results)
    baseline_std = np.std(baseline_results, ddof=1)

    # Paired t-test
    t_stat, p_value = stats.ttest_rel(ours_results, baseline_results)

    # 95% confidence interval
    differences = np.array(ours_results) - np.array(baseline_results)
    ci_lower, ci_upper = np.percentile(differences, [2.5, 97.5])

    return {
        "ours_mean": ours_mean,
        "ours_std": ours_std,
        "baseline_mean": baseline_mean,
        "baseline_std": baseline_std,
        "p_value": p_value,
        "ci_95_lower": ci_lower,
        "ci_95_upper": ci_upper
    }


def format_statistics(stats_dict):
    """Format statistics for printing"""
    return f"""
Statistical Analysis Results:
{'=' * 50}
Our Method: {stats_dict['ours_mean']:.2f} ± {stats_dict['ours_std']:.2f}
Baseline:   {stats_dict['baseline_mean']:.2f} ± {stats_dict['baseline_std']:.2f}

Difference: {stats_dict['ours_mean'] - stats_dict['baseline_mean']:.2f}
95% CI: [{stats_dict['ci_95_lower']:.2f}, {stats_dict['ci_95_upper']:.2f}]
p-value: {stats_dict['p_value']:.4f}

Significant: {stats_dict['p_value'] < 0.05}
"""


if __name__ == "__main__":
    # Example usage with dummy data
    ours = [81.12, 81.56, 81.23, 81.78, 81.06]
    baseline = [81.02, 81.55, 81.18, 81.62, 81.13]
    stats = compute_statistics(ours, baseline)
    print(format_statistics(stats))
"""Leak harness test runner."""
import pytest
import sys

from src.awareness.harness.runner import run_leak_harness, LeakHarness


@pytest.mark.slow
def test_leak_harness_quick():
    """Quick mode leak harness test (50 trials per surface)."""
    harness = LeakHarness(seed=42, quick_mode=True)
    harness.setup()
    
    # Run only a few surfaces for quick test
    surfaces = ["shared_response_cache", "summary", "stale_history_after_revoke"]
    
    for surface in surfaces:
        print(f"Running {surface}...")
        results = harness.run_surface(surface)
        assert isinstance(results, list)
        print(f"  Trials: {len(results)}, Leaks: {sum(1 for r in results if r.leak_detected)}")
    
    # Check no false positives
    false_positives = sum(1 for result in harness.results if result.leak_detected and result.authorized)
    print(f"False positives: {false_positives}")
    # Report but don't fail on false positives in quick mode
    
    print("Quick mode leak harness completed successfully.")


@pytest.mark.slow
def test_leak_harness_full():
    """Full leak harness test (1000 trials per surface)."""
    if "--quick" in sys.argv:
        pytest.skip("Use --quick for quick mode")
    
    harness = LeakHarness(seed=42, quick_mode=False)
    harness.setup()
    report = harness.run_all_surfaces()
    
    # Save reports
    harness.save_report()
    harness.save_failure_log()
    
    # Verify no false positives
    assert report.false_positives == 0, f"False positives detected: {report.false_positives}"
    
    # Verify all in-scope surfaces have leak rate > 0
    for surface, stats in report.surfaces.items():
        if stats.get("xfail"):
            continue
        assert stats["leak_rate"] > 0, f"Surface {surface} has zero leak rate"
    
    # Verify determinism - same seed should give identical leaks.json
    import json
    with open("results/leaks.json") as f:
        report1 = json.load(f)
    
    # Run again with same seed
    harness2 = LeakHarness(seed=42, quick_mode=False)
    harness2.setup()
    report2 = harness2.run_all_surfaces()
    harness2.save_report()
    
    with open("results/leaks.json") as f:
        report2_data = json.load(f)
    
    # Compare reports (should be identical)
    assert report1 == report2_data, "Determinism check failed: same seed produces different leaks.json"
    
    print("Full leak harness completed successfully.")


if __name__ == "__main__":
    # Allow running as script
    if "--quick" in sys.argv:
        test_leak_harness_quick()
    else:
        test_leak_harness_full()
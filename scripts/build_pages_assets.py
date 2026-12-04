import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "docs" / "portfolio"
DESTINATION = ROOT / "web" / "assets"
REQUIRED_ASSETS = (
    "shasta_demo.gif",
    "shasta_dashboard_preview.png",
    "shasta_area_storage.png",
    "shasta_mask_workflow.jpg",
    "shasta_results_card.png",
    "shasta_time_series.png",
)


def main():
    missing = [name for name in REQUIRED_ASSETS if not (SOURCE / name).is_file()]
    if missing:
        raise FileNotFoundError(
            "Missing portfolio assets. Generate them first with "
            "`python scripts/generate_portfolio_assets.py`: " + ", ".join(missing)
        )
    DESTINATION.mkdir(parents=True, exist_ok=True)
    for name in REQUIRED_ASSETS:
        shutil.copy2(SOURCE / name, DESTINATION / name)
    print(f"Prepared {len(REQUIRED_ASSETS)} GitHub Pages assets in {DESTINATION}.")


if __name__ == "__main__":
    main()

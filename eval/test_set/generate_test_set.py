"""Generate synthetic hand-built eval cases for the contradiction checker."""
from __future__ import annotations

import json
from pathlib import Path

OUT_DIR = Path(__file__).parent
OUT_DIR.mkdir(exist_ok=True)

CASES = [
    {
        "id": "case_01",
        "topic": "Global EV sales in 2023",
        "sources": [
            {"id": "s0", "title": "Reuters", "text": "Global EV sales reached 14 million vehicles in 2023."},
            {"id": "s1", "title": "Bloomberg", "text": "Worldwide EV sales hit 13 million in 2023."},
        ],
        "ground_truth": {
            "clusters": [
                ["Global EV sales reached 14 million vehicles in 2023.", "Worldwide EV sales hit 13 million in 2023."],
            ],
            "contradicting_clusters": [0],
        },
    },
    {
        "id": "case_02",
        "topic": "Tesla Model 3 price cut",
        "sources": [
            {"id": "s0", "title": "Electrek", "text": "Tesla cut the Model 3 price by 10 percent this quarter."},
            {"id": "s1", "title": "InsideEVs", "text": "The Tesla Model 3 is now 10 percent cheaper for buyers."},
        ],
        "ground_truth": {
            "clusters": [
                ["Tesla cut the Model 3 price by 10 percent this quarter.", "The Tesla Model 3 is now 10 percent cheaper for buyers."],
            ],
            "contradicting_clusters": [],
        },
    },
    {
        "id": "case_03",
        "topic": "Falcon 9 landing success",
        "sources": [
            {"id": "s0", "title": "SpaceNews", "text": "SpaceX has landed every Falcon 9 booster since 2021."},
            {"id": "s1", "title": "Ars Technica", "text": "SpaceX has failed to recover several Falcon 9 boosters since 2021."},
        ],
        "ground_truth": {
            "clusters": [
                ["SpaceX has landed every Falcon 9 booster since 2021.", "SpaceX has failed to recover several Falcon 9 boosters since 2021."],
            ],
            "contradicting_clusters": [0],
        },
    },
    {
        "id": "case_04",
        "topic": "US inflation in 2023",
        "sources": [
            {"id": "s0", "title": "WSJ", "text": "US inflation finished 2023 at 3.4 percent."},
            {"id": "s1", "title": "FT", "text": "Annual inflation in the United States was 3.4 percent in December 2023."},
        ],
        "ground_truth": {
            "clusters": [
                ["US inflation finished 2023 at 3.4 percent.", "Annual inflation in the United States was 3.4 percent in December 2023."],
            ],
            "contradicting_clusters": [],
        },
    },
    {
        "id": "case_05",
        "topic": "OpenAI GPT-5 announcement",
        "sources": [
            {"id": "s0", "title": "TechCrunch", "text": "OpenAI announced GPT-5 will launch in June 2025."},
            {"id": "s1", "title": "The Verge", "text": "OpenAI has not announced a GPT-5 release date."},
        ],
        "ground_truth": {
            "clusters": [
                ["OpenAI announced GPT-5 will launch in June 2025.", "OpenAI has not announced a GPT-5 release date."],
            ],
            "contradicting_clusters": [0],
        },
    },
    {
        "id": "case_06",
        "topic": "Amazon rainforest deforestation",
        "sources": [
            {"id": "s0", "title": "Mongabay", "text": "Brazil lost 9,000 square kilometers of Amazon forest in 2023."},
            {"id": "s1", "title": "Reuters", "text": "Brazil lost about 9,000 sq km of Amazon forest in 2023."},
        ],
        "ground_truth": {
            "clusters": [
                ["Brazil lost 9,000 square kilometers of Amazon forest in 2023.", "Brazil lost about 9,000 sq km of Amazon forest in 2023."],
            ],
            "contradicting_clusters": [],
        },
    },
    {
        "id": "case_07",
        "topic": "Federal interest rates",
        "sources": [
            {"id": "s0", "title": "CNBC", "text": "The Fed cut rates by 25 basis points in July 2024."},
            {"id": "s1", "title": "Bloomberg", "text": "The Federal Reserve raised rates by 25 basis points in July 2024."},
        ],
        "ground_truth": {
            "clusters": [
                ["The Fed cut rates by 25 basis points in July 2024.", "The Federal Reserve raised rates by 25 basis points in July 2024."],
            ],
            "contradicting_clusters": [0],
        },
    },
    {
        "id": "case_08",
        "topic": "Apple Vision Pro sales",
        "sources": [
            {"id": "s0", "title": "Bloomberg", "text": "Apple sold fewer than half a million Vision Pro headsets in 2024."},
            {"id": "s1", "title": "MacRumors", "text": "Apple sold 400,000 Vision Pro units in 2024."},
        ],
        "ground_truth": {
            "clusters": [
                ["Apple sold fewer than half a million Vision Pro headsets in 2024.", "Apple sold 400,000 Vision Pro units in 2024."],
            ],
            "contradicting_clusters": [],
        },
    },
    {
        "id": "case_09",
        "topic": "COVID-19 vaccine efficacy",
        "sources": [
            {"id": "s0", "title": "Lancet", "text": "The vaccine was 95 percent effective in the phase 3 trial."},
            {"id": "s1", "title": "Stat News", "text": "The vaccine showed 94 percent efficacy in the phase 3 trial."},
        ],
        "ground_truth": {
            "clusters": [
                ["The vaccine was 95 percent effective in the phase 3 trial.", "The vaccine showed 94 percent efficacy in the phase 3 trial."],
            ],
            "contradicting_clusters": [],
        },
    },
    {
        "id": "case_10",
        "topic": "NVIDIA market cap",
        "sources": [
            {"id": "s0", "title": "Reuters", "text": "NVIDIA became the largest company in the world by market cap in June 2024."},
            {"id": "s1", "title": "CNBC", "text": "NVIDIA was briefly the world's most valuable public company in June 2024."},
        ],
        "ground_truth": {
            "clusters": [
                ["NVIDIA became the largest company in the world by market cap in June 2024.", "NVIDIA was briefly the world's most valuable public company in June 2024."],
            ],
            "contradicting_clusters": [],
        },
    },
    {
        "id": "case_11",
        "topic": "Tokyo 2020 Olympics cost",
        "sources": [
            {"id": "s0", "title": "BBC", "text": "The Tokyo Olympics cost more than $15 billion."},
            {"id": "s1", "title": "NHK", "text": "The Tokyo Games cost $3.2 billion more than planned."},
        ],
        "ground_truth": {
            "clusters": [
                ["The Tokyo Olympics cost more than $15 billion.", "The Tokyo Games cost $3.2 billion more than planned."],
            ],
            "contradicting_clusters": [],
        },
    },
    {
        "id": "case_12",
        "topic": "Global temperature record",
        "sources": [
            {"id": "s0", "title": "NASA", "text": "2023 was the hottest year on record."},
            {"id": "s1", "title": "NOAA", "text": "2023 was the warmest year since records began."},
        ],
        "ground_truth": {
            "clusters": [
                ["2023 was the hottest year on record.", "2023 was the warmest year since records began."],
            ],
            "contradicting_clusters": [],
        },
    },
    {
        "id": "case_13",
        "topic": "Google layoffs 2023",
        "sources": [
            {"id": "s0", "title": "CNBC", "text": "Google laid off 12,000 employees in January 2023."},
            {"id": "s1", "title": "The Verge", "text": "Google laid off 6 percent of its workforce, around 12,000 workers."},
        ],
        "ground_truth": {
            "clusters": [
                ["Google laid off 12,000 employees in January 2023.", "Google laid off 6 percent of its workforce, around 12,000 workers."],
            ],
            "contradicting_clusters": [],
        },
    },
    {
        "id": "case_14",
        "topic": "Saudi Aramco IPO valuation",
        "sources": [
            {"id": "s0", "title": "WSJ", "text": "Saudi Aramco was valued at $1.7 trillion in its IPO."},
            {"id": "s1", "title": "FT", "text": "Saudi Aramco's IPO valued the company at $1.88 trillion."},
        ],
        "ground_truth": {
            "clusters": [
                ["Saudi Aramco was valued at $1.7 trillion in its IPO.", "Saudi Aramco's IPO valued the company at $1.88 trillion."],
            ],
            "contradicting_clusters": [0],
        },
    },
    {
        "id": "case_15",
        "topic": "Moon landing crew size",
        "sources": [
            {"id": "s0", "title": "NASA", "text": "Apollo 11 landed two astronauts on the lunar surface."},
            {"id": "s1", "title": "Space.com", "text": "Three astronauts flew on Apollo 11, and two walked on the Moon."},
        ],
        "ground_truth": {
            "clusters": [
                ["Apollo 11 landed two astronauts on the lunar surface.", "Three astronauts flew on Apollo 11, and two walked on the Moon."],
            ],
            "contradicting_clusters": [],
        },
    },
]


def main() -> None:
    for case in CASES:
        path = OUT_DIR / f"{case['id']}.json"
        with open(path, "w", encoding="utf-8") as f:
            json.dump(case, f, indent=2)
        print(f"Wrote {path}")


if __name__ == "__main__":
    main()

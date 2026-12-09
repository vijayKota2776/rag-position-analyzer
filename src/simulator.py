"""Interactive 10-chunk position simulator grounded in historical Dataset A accuracies."""

from dataclasses import dataclass
from typing import Dict, List
import pandas as pd

from src.data import get_position_accuracy_df
from src.statistics import compute_wald_ci


@dataclass(frozen=True)
class SimulatedChunk:
    """Represents one context chunk placed into a 10-slot RAG prompt."""

    chunk_id: str
    title: str
    snippet: str
    is_gold: bool
    retriever_rank: int
    relevance_score: float


SAMPLE_GOLD_CHUNK = SimulatedChunk(
    chunk_id="C-GOLD",
    title="Minimum Wage & Piece-Rate Schedule (Kutch Salt Pan Workers)",
    snippet=(
        "Under the Kutch Salt Workers Co-operative Federation wage circular (Section 4.2), "
        "seasonal agariya workers receive a guaranteed minimum rate of INR 485 per metric ton "
        "of harvested crystal salt plus a 12% protective-gear allowance."
    ),
    is_gold=True,
    retriever_rank=1,
    relevance_score=0.94,
)

SAMPLE_DISTRACTORS: List[SimulatedChunk] = [
    SimulatedChunk(
        chunk_id="C-D1",
        title="Brine Density Monitoring Log — Little Rann Zone B",
        snippet="Daily Baumé hydrometer readings ranged from 24.5° to 26.0° Bé prior to crystallization.",
        is_gold=False,
        retriever_rank=2,
        relevance_score=0.78,
    ),
    SimulatedChunk(
        chunk_id="C-D2",
        title="Co-operative Transport & Weighbridge Timings",
        snippet="Federation weighbridges at Halvad and Kharaghoda operate from 06:00 to 19:30 IST.",
        is_gold=False,
        retriever_rank=3,
        relevance_score=0.73,
    ),
    SimulatedChunk(
        chunk_id="C-D3",
        title="Solar Pond Bund Maintenance Guidelines",
        snippet="Clay embankment repairs must be completed before November brine pumping begins.",
        is_gold=False,
        retriever_rank=4,
        relevance_score=0.69,
    ),
    SimulatedChunk(
        chunk_id="C-D4",
        title="Annual Monsoon Evacuation Protocol",
        snippet="All temporary pan shelters are dismantled by June 10 ahead of seasonal flooding.",
        is_gold=False,
        retriever_rank=5,
        relevance_score=0.64,
    ),
    SimulatedChunk(
        chunk_id="C-D5",
        title="Potable Water Tanker Dispatch Schedule",
        snippet="Mobile drinking-water tankers visit clusters 1 through 8 every alternate morning.",
        is_gold=False,
        retriever_rank=6,
        relevance_score=0.60,
    ),
    SimulatedChunk(
        chunk_id="C-D6",
        title="District Co-operative Audit Summary (FY24)",
        snippet="Total membership rose to 14,200 registered salt farming households across three talukas.",
        is_gold=False,
        retriever_rank=7,
        relevance_score=0.56,
    ),
    SimulatedChunk(
        chunk_id="C-D7",
        title="Solar Lantern Distribution Ledger",
        snippet="Rechargeable LED units were issued to 820 remote pan-site camps in January.",
        is_gold=False,
        retriever_rank=8,
        relevance_score=0.51,
    ),
    SimulatedChunk(
        chunk_id="C-D8",
        title="Packaging & Iodization Plant Maintenance",
        snippet="Iodate spray nozzles are calibrated weekly during peak dispatch months.",
        is_gold=False,
        retriever_rank=9,
        relevance_score=0.47,
    ),
    SimulatedChunk(
        chunk_id="C-D9",
        title="Historical Rainfall Archive — Surendranagar",
        snippet="Long-term average annual rainfall in the eastern fringe is 412 mm.",
        is_gold=False,
        retriever_rank=10,
        relevance_score=0.42,
    ),
]


def build_prompt_arrangement(
    gold_position: int,
    distractor_order: str = "relevance_desc",
) -> List[Dict[str, object]]:
    """Place the gold chunk at 1-indexed `gold_position` among 9 distractors."""
    if not 1 <= gold_position <= 10:
        raise ValueError("gold_position must be between 1 and 10.")

    distractors = list(SAMPLE_DISTRACTORS)
    if distractor_order == "relevance_asc":
        distractors.reverse()
    elif distractor_order == "u_shaped":
        # Strongest distractors placed near edges, weaker ones toward middle
        distractors = [
            SAMPLE_DISTRACTORS[0],
            SAMPLE_DISTRACTORS[2],
            SAMPLE_DISTRACTORS[4],
            SAMPLE_DISTRACTORS[6],
            SAMPLE_DISTRACTORS[8],
            SAMPLE_DISTRACTORS[7],
            SAMPLE_DISTRACTORS[5],
            SAMPLE_DISTRACTORS[3],
            SAMPLE_DISTRACTORS[1],
        ]

    slots: List[SimulatedChunk] = []
    d_idx = 0
    for pos in range(1, 11):
        if pos == gold_position:
            slots.append(SAMPLE_GOLD_CHUNK)
        else:
            slots.append(distractors[d_idx])
            d_idx += 1

    pos_df = get_position_accuracy_df()
    acc_map = dict(zip(pos_df["position"], pos_df["accuracy"]))

    arranged = []
    for pos, chunk in enumerate(slots, start=1):
        if pos <= 3:
            zone = "Beginning (Primacy)"
        elif pos <= 7:
            zone = "Middle (Lost-in-the-Middle)"
        else:
            zone = "End (Recency)"

        arranged.append(
            {
                "position": pos,
                "zone": zone,
                "chunk_id": chunk.chunk_id,
                "title": chunk.title,
                "snippet": chunk.snippet,
                "is_gold": chunk.is_gold,
                "role": "Gold Chunk" if chunk.is_gold else "Distractor",
                "relevance_score": chunk.relevance_score,
                "historical_pos_accuracy_pct": acc_map[pos] * 100.0,
            }
        )
    return arranged


def get_simulated_position_estimate(gold_position: int) -> Dict[str, object]:
    """Return historical Dataset A estimate for a simulated gold-chunk placement."""
    if not 1 <= gold_position <= 10:
        raise ValueError("gold_position must be between 1 and 10.")

    pos_df = get_position_accuracy_df()
    row = pos_df.loc[pos_df["position"] == gold_position].iloc[0]
    p = float(row["accuracy"])
    n = int(row["n"])
    ci = compute_wald_ci(p, n)

    best_acc = float(pos_df["accuracy"].max())
    worst_acc = float(pos_df["accuracy"].min())

    return {
        "position": gold_position,
        "zone": str(row["zone"]),
        "expected_accuracy_pct": p * 100.0,
        "ci_lower_pct": ci.lower_pct,
        "ci_upper_pct": ci.upper_pct,
        "delta_vs_best_pp": (p - best_acc) * 100.0,
        "delta_vs_worst_pp": (p - worst_acc) * 100.0,
        "estimate_disclaimer": (
            "Historical dataset-based estimate derived from Dataset A (n=100 questions/position), "
            "not a live LLM test execution."
        ),
    }


def compare_zone_placements() -> pd.DataFrame:
    """Compare Beginning (Pos 1), Middle (Pos 6), and End (Pos 10) gold placements."""
    pos_df = get_position_accuracy_df()
    rows = []
    for label, pos in [
        ("Beginning Placement (Pos 1)", 1),
        ("Middle Placement (Pos 6 — Worst)", 6),
        ("End Placement (Pos 10)", 10),
    ]:
        est = get_simulated_position_estimate(pos)
        rows.append(
            {
                "placement": label,
                "position": pos,
                "zone": est["zone"],
                "historical_accuracy_pct": est["expected_accuracy_pct"],
                "ci_95": f"{est['ci_lower_pct']:.1f}% – {est['ci_upper_pct']:.1f}%",
                "delta_vs_best_pp": est["delta_vs_best_pp"],
            }
        )
    best_all = float(pos_df["accuracy"].max()) * 100.0
    for r in rows:
        r["relative_to_pos1_pct"] = (r["historical_accuracy_pct"] / best_all) * 100.0
    return pd.DataFrame(rows)

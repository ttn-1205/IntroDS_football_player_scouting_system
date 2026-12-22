"""Feature definitions and paths for the frozen compact benchmark inputs."""

from pathlib import Path

import pandas as pd


TRANSFER_CATEGORICAL = ("role", "player_prior_league", "destination_prior_league")
SQUAD_CATEGORICAL = ("role", "league")
TRANSFER_CORE = ("recent_mean_rating", "prior_rating_role_percentile", "club_possession_pct")
SQUAD_CORE = ("role_players_900", "recent_role_regulars", "role_players_450", "club_xg_diff_per_game")
TRANSFER_BROAD = (
    *TRANSFER_CORE, "prior_rating", "prior_minutes", "prior_starts_share", "age_at_cutoff", "recent_start_share",
    "recent_minutes_per_appearance", "recent_days_since_appearance", "prior_npxg_per90", "prior_xa_per90",
    "prior_shots_per90", "prior_chances_per90", "prior_box_touches_per90", "prior_pass_accuracy",
    "prior_line_breaking_passes_per90", "prior_dribbles_per90", "prior_aerial_win_pct", "prior_tackles_per90",
    "prior_interceptions_per90", "prior_clearances_per90", "prior_recoveries_per90", "prior_save_pct",
    "prior_goals_prevented_per90", "role_players_450", "role_median_rating", "role_top_minutes_share",
    "rating_vs_destination_role", "xa_vs_destination_role", "same_prior_league", "club_xg_diff_per_game",
)
SQUAD_BROAD = (
    *SQUAD_CORE, "role_top_minutes_share", "role_minutes_per_club_game", "role_median_quality_percentile",
    "role_median_rating", "role_best_rating", "role_median_age", "role_median_xa_per90", "role_median_npxg_per90",
    "recent_role_formation_slots", "recent_role_starters", "recent_role_top_start_share", "recent_role_rating",
    "club_xg_per_game", "club_xga_per_game", "club_possession_pct", "club_shots_on_target_per_game",
    "club_box_touches_per_game",
)
LEGACY_NUMERIC = (
    "prior_average_rating", "prior_rated_matches", "prior_role_starts", "prior_role_avg_rating", "prior_npxg_p90",
    "prior_xa_p90", "prior_interceptions_p90", "destination_role_rated_matches", "destination_role_avg_rating",
    "destination_role_incumbents", "coach_matches", "coach_possession", "coach_xg", "coach_shots",
    "coach_box_touches", "coach_opp_half_pass_share", "coach_set_play_xg_share",
)


def normalize_date(value):
    date = pd.to_datetime(f"2024-{value}", format="%Y-%m-%d", errors="raise")
    return date.strftime("%m-%d")


def prepared_table(prepared: Path, scout_date: str, label_version: str, dataset: str) -> Path:
    """Locate a feature table in the original benchmark data layout."""
    return prepared / f"{label_version}_{normalize_date(scout_date)}" / f"{dataset}.parquet"

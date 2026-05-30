from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd


STANDARD_NAME_MAP = {
    "name": "name",
    "title": "name",
    "platform": "platform",
    "genre": "genre",
    "publisher": "publisher",
    "developer": "developer",
    "year_of_release": "year_of_release",
    "year": "year_of_release",
    "critic_score": "critic_score",
    "critic_count": "critic_count",
    "user_score": "user_score",
    "user_count": "user_count",
    "na_sales": "na_sales",
    "eu_sales": "eu_sales",
    "jp_sales": "jp_sales",
    "other_sales": "other_sales",
    "global_sales": "global_sales",
    "rating": "rating",
}

NUMERIC_COLUMNS = [
    "year_of_release",
    "critic_score",
    "critic_count",
    "user_score",
    "user_count",
    "na_sales",
    "eu_sales",
    "jp_sales",
    "other_sales",
    "global_sales",
]

REGION_LABELS = {
    "na_sales": "North America",
    "eu_sales": "Europe",
    "jp_sales": "Japan",
    "other_sales": "Other Regions",
}


def normalize_columns(df: pd.DataFrame) -> pd.DataFrame:
    renamed = {}
    for column in df.columns:
        key = column.strip().lower()
        renamed[column] = STANDARD_NAME_MAP.get(key, key)
    return df.rename(columns=renamed)


def load_and_clean(csv_path: Path) -> pd.DataFrame:
    df = pd.read_csv(csv_path)
    df = normalize_columns(df)

    for column in NUMERIC_COLUMNS:
        if column in df.columns:
            df[column] = pd.to_numeric(df[column], errors="coerce")

    required = ["name", "platform", "genre", "global_sales"]
    missing = [column for column in required if column not in df.columns]
    if missing:
        raise ValueError(f"Missing required columns: {missing}")

    df = df.drop_duplicates().copy()
    df = df.dropna(subset=["name", "platform", "genre", "global_sales"]).copy()

    if "year_of_release" in df.columns:
        df = df[df["year_of_release"].between(1980, 2020, inclusive="both") | df["year_of_release"].isna()].copy()

    df["log_global_sales"] = np.log1p(df["global_sales"])
    df["sales_tier"] = pd.cut(
        df["global_sales"],
        bins=[-0.001, 0.1, 0.5, 1.0, 5.0, np.inf],
        labels=["Under 100K", "100K-500K", "500K-1M", "1M-5M", "Over 5M"],
    )

    if "year_of_release" in df.columns:
        df["era"] = pd.cut(
            df["year_of_release"],
            bins=[1979, 1999, 2005, 2010, 2020],
            labels=["1980-1999", "2000-2005", "2006-2010", "2011-2020"],
        )
    else:
        df["era"] = pd.Series(dtype="object")

    df["has_critic_score"] = df["critic_score"].notna() if "critic_score" in df.columns else False
    df["has_user_score"] = df["user_score"].notna() if "user_score" in df.columns else False

    return df


def build_regional_sales_long(df: pd.DataFrame) -> pd.DataFrame:
    available_region_columns = [column for column in REGION_LABELS if column in df.columns]
    id_columns = ["name", "platform", "genre", "year_of_release", "era", "global_sales"]
    if "publisher" in df.columns:
        id_columns.insert(3, "publisher")
    region_df = (
        df[id_columns + available_region_columns]
        .melt(
            id_vars=id_columns,
            value_vars=available_region_columns,
            var_name="sales_region_code",
            value_name="regional_sales",
        )
        .dropna(subset=["regional_sales"])
    )
    region_df["sales_region"] = region_df["sales_region_code"].map(REGION_LABELS)
    return region_df


def group_correlation(frame: pd.DataFrame, score_column: str) -> float:
    subset = frame[[score_column, "global_sales"]].dropna()
    if len(subset) < 5:
        return np.nan
    return subset[score_column].corr(subset["global_sales"])


def build_genre_summary(df: pd.DataFrame) -> pd.DataFrame:
    summary = (
        df.groupby("genre")
        .agg(
            game_count=("name", "size"),
            avg_global_sales=("global_sales", "mean"),
            median_global_sales=("global_sales", "median"),
            avg_critic_score=("critic_score", "mean"),
            avg_user_score=("user_score", "mean"),
        )
        .reset_index()
    )

    summary["critic_sales_corr"] = summary["genre"].map(
        lambda genre: group_correlation(df[df["genre"] == genre], "critic_score")
    )
    summary["user_sales_corr"] = summary["genre"].map(
        lambda genre: group_correlation(df[df["genre"] == genre], "user_score")
    )

    return summary.sort_values("avg_global_sales", ascending=False)


def build_platform_year_summary(df: pd.DataFrame) -> pd.DataFrame:
    if "year_of_release" not in df.columns:
        return pd.DataFrame()

    platform_order = (
        df.groupby("platform")["global_sales"]
        .sum()
        .sort_values(ascending=False)
        .head(10)
        .index
    )

    filtered = df[df["platform"].isin(platform_order)].copy()
    summary = (
        filtered.groupby(["platform", "year_of_release", "era"])
        .agg(
            total_global_sales=("global_sales", "sum"),
            avg_global_sales=("global_sales", "mean"),
            median_global_sales=("global_sales", "median"),
            avg_critic_score=("critic_score", "mean"),
            avg_user_score=("user_score", "mean"),
            game_count=("name", "size"),
        )
        .reset_index()
        .sort_values(["platform", "year_of_release"])
    )
    return summary


def build_publisher_summary(df: pd.DataFrame) -> pd.DataFrame:
    if "publisher" not in df.columns:
        return pd.DataFrame()

    summary = (
        df.groupby("publisher")
        .agg(
            game_count=("name", "size"),
            total_global_sales=("global_sales", "sum"),
            avg_global_sales=("global_sales", "mean"),
            avg_critic_score=("critic_score", "mean"),
            avg_user_score=("user_score", "mean"),
        )
        .reset_index()
        .sort_values("total_global_sales", ascending=False)
        .head(20)
    )
    return summary


def build_summary_metrics(df: pd.DataFrame, genre_summary: pd.DataFrame) -> dict:
    metrics = {
        "overall_critic_sales_corr": group_correlation(df, "critic_score"),
        "overall_user_sales_corr": group_correlation(df, "user_score"),
        "game_count": int(len(df)),
        "genre_count": int(df["genre"].nunique()),
        "platform_count": int(df["platform"].nunique()),
    }

    if "year_of_release" in df.columns:
        metrics["year_min"] = int(df["year_of_release"].dropna().min()) if df["year_of_release"].notna().any() else None
        metrics["year_max"] = int(df["year_of_release"].dropna().max()) if df["year_of_release"].notna().any() else None

    critic_top = genre_summary.dropna(subset=["critic_sales_corr"]).sort_values("critic_sales_corr", ascending=False)
    user_top = genre_summary.dropna(subset=["user_sales_corr"]).sort_values("user_sales_corr", ascending=False)

    metrics["top_critic_genre"] = critic_top.iloc[0]["genre"] if not critic_top.empty else None
    metrics["top_critic_genre_corr"] = (
        float(critic_top.iloc[0]["critic_sales_corr"]) if not critic_top.empty else None
    )
    metrics["top_user_genre"] = user_top.iloc[0]["genre"] if not user_top.empty else None
    metrics["top_user_genre_corr"] = float(user_top.iloc[0]["user_sales_corr"]) if not user_top.empty else None

    return metrics


def write_summary_markdown(metrics: dict, output_path: Path) -> None:
    def fmt(value: object) -> str:
        if value is None or (isinstance(value, float) and np.isnan(value)):
            return "N/A"
        if isinstance(value, float):
            return f"{value:.2f}"
        return str(value)

    lines = [
        "# Video Game Project Summary Metrics",
        "",
        f"- Games in cleaned dataset: {fmt(metrics.get('game_count'))}",
        f"- Genres in cleaned dataset: {fmt(metrics.get('genre_count'))}",
        f"- Platforms in cleaned dataset: {fmt(metrics.get('platform_count'))}",
        f"- Release year range: {fmt(metrics.get('year_min'))} to {fmt(metrics.get('year_max'))}",
        f"- Overall critic score vs sales correlation: {fmt(metrics.get('overall_critic_sales_corr'))}",
        f"- Overall user score vs sales correlation: {fmt(metrics.get('overall_user_sales_corr'))}",
        f"- Genre with strongest critic-sales relationship: {fmt(metrics.get('top_critic_genre'))} ({fmt(metrics.get('top_critic_genre_corr'))})",
        f"- Genre with strongest user-sales relationship: {fmt(metrics.get('top_user_genre'))} ({fmt(metrics.get('top_user_genre_corr'))})",
        "",
        "Use these numbers in the written report and in the dashboard captions once you have run the script on the raw CSV.",
    ]
    output_path.write_text("\n".join(lines))


def export_outputs(df: pd.DataFrame, output_dir: Path) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)

    games_clean = df.copy()
    regional_sales = build_regional_sales_long(df)
    genre_summary = build_genre_summary(df)
    platform_year_summary = build_platform_year_summary(df)
    publisher_summary = build_publisher_summary(df)
    metrics = build_summary_metrics(df, genre_summary)

    games_clean.to_csv(output_dir / "01_games_clean.csv", index=False)
    regional_sales.to_csv(output_dir / "02_regional_sales_long.csv", index=False)
    genre_summary.to_csv(output_dir / "03_genre_summary.csv", index=False)
    platform_year_summary.to_csv(output_dir / "04_platform_year_summary.csv", index=False)
    publisher_summary.to_csv(output_dir / "05_publisher_summary.csv", index=False)
    (output_dir / "06_summary_metrics.json").write_text(json.dumps(metrics, indent=2))
    write_summary_markdown(metrics, output_dir / "06_summary_metrics.md")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Prepare Tableau-ready files for the video game final project.")
    parser.add_argument("csv_path", help="Path to the raw Kaggle CSV file.")
    parser.add_argument(
        "--output-dir",
        default=str(Path(__file__).resolve().parent / "output"),
        help="Directory for Tableau-ready CSV outputs.",
    )
    return parser


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()

    csv_path = Path(args.csv_path).expanduser().resolve()
    output_dir = Path(args.output_dir).expanduser().resolve()

    df = load_and_clean(csv_path)
    export_outputs(df, output_dir)

    print(f"Prepared Tableau files in: {output_dir}")


if __name__ == "__main__":
    main()

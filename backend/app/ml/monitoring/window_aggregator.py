
import pandas as pd


def aggregate_by_time_window(
    df,
    date_column,
    window="ME",
):
    """
    Group records into monthly or weekly time windows.

    Parameters:
        df: Input pandas DataFrame.
        date_column: Name of the date column.
        window: "ME" for month-end or "W" for weekly windows.

    Returns:
        DataFrame containing each time window and its record count.
    """

    data = df.copy()

    if date_column not in data.columns:
        raise ValueError(
            f"Column '{date_column}' was not found in the dataset."
        )

    data[date_column] = pd.to_datetime(
        data[date_column],
        errors="coerce"
    )

    data = data.dropna(subset=[date_column])

    if data.empty:
        return pd.DataFrame(
            columns=["window_start", "record_count"]
        )

    data = data.set_index(date_column).sort_index()

    result = (
        data.resample(window)
        .size()
        .rename("record_count")
        .reset_index()
    )

    result = result.rename(
        columns={date_column: "window_start"}
    )

    return result

import ast
from pathlib import Path
from typing import Literal, Union

import numpy as np
import pandas as pd

from .base import BaseLoader


class MCPhasesLoader(BaseLoader):
    def __init__(self, root_folder: Path):
        """Loader for the mcPHASES dataset.

        The mCPHASES dataset contains data from
        Fitbit,

        Parameters
        ----------
        root_folder : str or os.PathLike or pathlib.Path
            Path to the roo folder containing the unzipped
            files from the mcPHASES dataset.
        """
        self.root_folder = root_folder
        self.subject_info = None
        self.start_dates = {}

    def load_calories(
        self,
        user_id: str,
        start_date: pd.Timestamp = None,
        end_date: pd.Timestamp = None,
        chunksize=100000,
        source: Literal["raw", "processed"] = "processed",
    ) -> pd.DataFrame:
        pass

    def load_active_minutes(
        self,
        user_id: str,
        start_date: pd.Timestamp = None,
        end_date: pd.Timestamp = None,
        chunksize=100000,
        source: Literal["raw", "processed"] = "processed",
    ) -> pd.DataFrame:
        pass

    def load_active_zone_minutes(
        self,
        user_id: str,
        start_date: pd.Timestamp = None,
        end_date: pd.Timestamp = None,
        chunksize=100000,
        source: Literal["raw", "processed"] = "processed",
    ) -> pd.DataFrame:
        pass

    def load_altitude(
        self,
        user_id: str,
        start_date: pd.Timestamp = None,
        end_date: pd.Timestamp = None,
        chunksize=100000,
        source: Literal["raw", "processed"] = "processed",
    ) -> pd.DataFrame:
        pass

    def load_calories(
        self,
        user_id: str,
        start_date: pd.Timestamp = None,
        end_date: pd.Timestamp = None,
        chunksize=100000,
        source: Literal["raw", "processed"] = "processed",
    ) -> pd.DataFrame:
        pass

    def load_computed_temperature(
        self,
        user_id: str,
        start_date: pd.Timestamp = None,
        end_date: pd.Timestamp = None,
        chunksize=100000,
        source: Literal["raw", "processed"] = "processed",
    ) -> pd.DataFrame:
        pass

    def load_demographic_v02_max(
        self,
        user_id: str,
        start_date: pd.Timestamp = None,
        end_date: pd.Timestamp = None,
        chunksize=100000,
        source: Literal["raw", "processed"] = "processed",
    ) -> pd.DataFrame:
        pass

    def load_distance(
        self,
        user_id: str,
        start_date: pd.Timestamp = None,
        end_date: pd.Timestamp = None,
        chunksize=100000,
        source: Literal["raw", "processed"] = "processed",
    ) -> pd.DataFrame:
        pass

    def load_estimated_oxygen_variation(
        self,
        user_id: str,
        start_date: pd.Timestamp = None,
        end_date: pd.Timestamp = None,
        chunksize=100000,
        source: Literal["raw", "processed"] = "processed",
    ) -> pd.DataFrame:
        pass

    def load_exercise(
        self,
        user_id: str,
        start_date: pd.Timestamp = None,
        end_date: pd.Timestamp = None,
        chunksize=100000,
        source: Literal["raw", "processed"] = "processed",
    ) -> pd.DataFrame:
        pass

    def load_glucose(
        self,
        user_id: str,
        start_date: pd.Timestamp = None,
        end_date: pd.Timestamp = None,
        chunksize=100000,
        source: Literal["raw", "processed"] = "processed",
    ) -> pd.DataFrame:
        pass

    def load_heart_rate(
        self,
        user_id: str,
        start_date: pd.Timestamp = None,
        end_date: pd.Timestamp = None,
        chunksize=100000,
        time_col: str = "utc_time",
        source: Literal["raw", "processed"] = "processed",
    ) -> pd.DataFrame:
        if source == "raw":
            iter_csv = pd.read_csv(
                self.root_folder / "heart_rate.csv", iterator=True, chunksize=chunksize
            )
            hr = pd.concat([chunk[chunk["id"] == user_id] for chunk in iter_csv])
        elif source == "processed":
            path_to_file = self.root_folder / "_processed" / f"{user_id}" / "hr.csv"
            if not path_to_file.exists():
                return pd.DataFrame()
            hr = pd.read_csv(self.root_folder / "_processed" / f"{user_id}" / "hr.csv")

        hr = hr.sort_values(["day_in_study", "timestamp"])

        hr = hr.rename(columns={"bpm": "heart_rate", "timestamp": "utc_time"})
        hr["day_in_study"] = hr["day_in_study"].astype(float)
        hr["utc_time"] = pd.to_timedelta(hr["utc_time"])
        hr = hr.sort_values(["day_in_study", "utc_time"], ascending=True)
        user_start_date = self._get_user_start_date(user_id=user_id)

        hr["utc_time"] = (
            user_start_date
            + hr["utc_time"]
            + pd.to_timedelta(hr["day_in_study"] - 1, unit="d")
        )
        hr["local_time"] = hr["utc_time"]
        hr["timezone_offset"] = pd.Timedelta(0)
        if not (start_date is None):
            hr = hr[hr[time_col] >= pd.Timestamp(start_date)]
        if not (end_date is None):
            hr = hr[hr[time_col] < pd.Timestamp(end_date)]
        return hr

    def load_hrv_samples(
        self,
        user_id: str,
        start_date: pd.Timestamp = None,
        end_date: pd.Timestamp = None,
        chunksize=100000,
        source: Literal["raw", "processed"] = "processed",
    ) -> pd.DataFrame:
        pass

    def load_height_and_weight(
        self,
        user_id: str,
        start_date: pd.Timestamp = None,
        end_date: pd.Timestamp = None,
        chunksize=100000,
        source: Literal["raw", "processed"] = "processed",
    ) -> pd.DataFrame:
        pass

    def load_hormones(
        self,
        user_id: str,
        start_date: pd.Timestamp = None,
        end_date: pd.Timestamp = None,
        chunksize=100000,
        source: Literal["raw", "processed"] = "processed",
    ) -> pd.DataFrame:
        pass

    def load_respiration_summaries(
        self,
        user_id,
        start_date=None,
        end_date=None,
        chunksize=10000,
        source: Literal["raw", "processed"] = "raw",
    ) -> pd.DataFrame:
        pass

    def load_resting_heart_rate(
        self,
        user_id: str,
        start_date: Union[pd.Timestamp, None] = None,
        end_date: Union[pd.Timestamp, None] = None,
        chunksize=10000,
        source: Literal["raw", "processed"] = "raw",
    ) -> pd.DataFrame:
        pass

    def load_self_report(
        self,
        user_id: str,
        start_date: pd.Timestamp = None,
        end_date: pd.Timestamp = None,
        chunksize=100000,
        source: Literal["raw", "processed"] = "processed",
    ) -> pd.DataFrame:
        pass

    def load_subject_info(self) -> pd.DataFrame:
        if self.subject_info is None:
            self.subject_info = pd.read_csv(self.root_folder / "subject-info.csv")
        return self.subject_info

    def load_sleep_stages(
        self,
        user_id,
        start_date=None,
        end_date=None,
        chunksize=100000,
        source: Literal["raw", "processed"] = "raw",
    ) -> pd.DataFrame:
        if source == "raw":
            iter_csv = pd.read_csv(
                self.root_folder / "sleep.csv", iterator=True, chunksize=chunksize
            )
            sleep = pd.concat([chunk[chunk["id"] == user_id] for chunk in iter_csv])
        elif source == "processed":
            path_to_file = self.root_folder / "_processed" / f"{user_id}" / "sleep.csv"
            if not path_to_file.exists():
                return pd.DataFrame()
            sleep = pd.read_csv(
                self.root_folder / "_processed" / f"{user_id}" / "sleep.csv"
            )

        sleep["sleep_summary_id"] = range(len(sleep))

        # One row per sleep segment.
        levels = [
            ast.literal_eval(value) if isinstance(value, str) else value
            for value in sleep["levels"]
        ]
        stages = pd.DataFrame.from_records(
            [
                {"sleep_summary_id": row_id, **segment}
                for row_id, value in enumerate(levels)
                for segment in value["data"]
            ],
            columns=[
                "sleep_summary_id",
                "dateTime",
                "level",
                "seconds",
            ],
        ).rename(
            columns={
                "dateTime": "local_time",
                "level": "type",
                "seconds": "duration_in_ms",
            }
        )
        stages = stages.merge(
            sleep[
                [
                    "sleep_summary_id",
                    "sleep_start_day_in_study",
                    "sleep_end_day_in_study",
                ]
            ],
            on="sleep_summary_id",
            how="left",
            validate="many_to_one",
        )

        stages["timezone_offset"] = pd.Timedelta(hours=0)
        stages["local_time"] = pd.to_datetime(stages["local_time"])
        stages["utc_time"] = stages["local_time"]

        stages["duration_in_ms"] *= 1000

        for col in ["sleep_start_day_in_study", "sleep_end_day_in_study"]:
            stages[col] = pd.to_numeric(stages[col])

        if not (start_date is None):
            stages = stages[stages["utc_time"] >= start_date]
        if not (end_date is None):
            stages = stages[stages["utc_time"] < end_date]

        return stages

    def load_sleep_summaries(
        self,
        user_id,
        start_date: Union[pd.Timestamp, None] = None,
        end_date: Union[pd.Timestamp, None] = None,
        source: Literal["raw", "processed"] = "raw",
        chunksize=100000,
        drop_duplicates: bool = True,
    ) -> pd.DataFrame:
        # TODO we need to add sleep score here
        if source == "raw":
            iter_csv = pd.read_csv(
                self.root_folder / "sleep.csv", iterator=True, chunksize=chunksize
            )
            sleep = pd.concat([chunk[chunk["id"] == user_id] for chunk in iter_csv])
        elif source == "processed":
            path_to_file = self.root_folder / "_processed" / f"{user_id}" / "sleep.csv"
            if not path_to_file.exists():
                return pd.DataFrame()
            sleep = pd.read_csv(
                self.root_folder / "_processed" / f"{user_id}" / "sleep.csv"
            )

        user_start_date = self._get_user_start_date(user_id=user_id)

        sleep = sleep.rename(
            columns={
                "sleep_start_timestamp": "utc_time",
                "sleep_end_timestamp": "utc_end_time",
                "duration": "duration_in_ms",
                "minutes_to_fall_asleep": "minutes_to_fall_asleep",
                "minutes_asleep": "minutes_asleep",
                "minutes_awake": "minutes_awake",
                "minutes_after_wakeup": "minutes_after_wakeup",
                "time_in_bed": "time_in_bed_in_milliseconds",
                "efficiency": "sleep_efficiency",
                "mainSleep": "main_sleep",
            }
        )
        sleep["sleep_start_day_in_study"] = sleep["sleep_start_day_in_study"].astype(
            float
        )
        sleep["utc_time"] = pd.to_timedelta(sleep["utc_time"])
        sleep["utc_end_time"] = pd.to_timedelta(sleep["utc_end_time"])

        sleep["utc_time"] = (
            user_start_date
            + sleep["utc_time"]
            + pd.to_timedelta(sleep["sleep_start_day_in_study"] - 1, unit="d")
        )

        sleep["utc_end_time"] = (
            user_start_date
            + sleep["utc_end_time"]
            + pd.to_timedelta(sleep["sleep_end_day_in_study"] - 1, unit="d")
        )
        sleep["local_time"] = sleep["utc_time"]
        sleep["local_end_time"] = sleep["utc_end_time"]
        sleep["timezone_offset"] = pd.Timedelta(0)
        sleep["calendar_date"] = sleep["utc_end_time"].dt.normalize()

        # Let's add the summary information to the main
        # sleep summary from the "levels" column
        levels = [
            ast.literal_eval(value) if isinstance(value, str) else value
            for value in sleep["levels"]
        ]

        # One row per original record, with flattened summary columns.
        summary = pd.json_normalize(
            [value["summary"] for value in levels], sep="_"
        )  # .add_prefix("summary_")
        summary.index = sleep.index

        sleep = pd.concat([sleep, summary], axis=1)
        sleep["sleep_summary_id"] = range(len(sleep))

        if not (start_date is None):
            sleep = sleep[
                sleep["calendar_date"] >= pd.Timestamp(start_date).normalize()
            ]
        if not (end_date is None):
            sleep = sleep[sleep["calendar_date"] < pd.Timestamp(end_date).normalize()]
        # There are several duplicate rows
        sleep = sleep.drop_duplicates(
            subset=["local_time", "local_end_time"], keep="first"
        )

        return sleep

    def load_sleep_summary(
        self,
        user_id: str,
        start_date: pd.Timestamp,
        end_date: pd.Timestamp,
        source: Literal["raw", "processed"] = "raw",
        chunksize=100000,
        drop_duplicates: bool = True,
    ) -> pd.DataFrame:
        return self.load_sleep_summaries(
            user_id=user_id,
            start_date=start_date,
            end_date=end_date,
            drop_duplicates=drop_duplicates,
        )

    def load_stress_score(
        self,
        user_id: str,
        start_date: pd.Timestamp,
        end_date: pd.Timestamp,
    ) -> pd.DataFrame:
        pass

    def get_user_list(self) -> list:
        return self.load_subject_info()["id"].unique()

    def get_user_ids(self) -> list:
        return self.get_user_list()

    def _get_user_start_date(
        self, user_id: str, sleep_stages: Union[pd.DataFrame, None] = None, **kwargs
    ) -> pd.Timestamp:
        """
        Sleep stages from the sleep data have the actual dates.
        We can use them to retrieve the correct start dates from the
        participants.
        """
        if not (user_id in self.start_dates.keys()):
            if sleep_stages is None:
                sleep_stages = self.load_sleep_stages(user_id=user_id, **kwargs)
            if len(sleep_stages) > 0:
                # Start date can be determined as
                # starting from the "sleep_start_day_in_study" corresponding to the
                # minimum local_time
                min_time = sleep_stages["local_time"].min().normalize()
                day_of_min_time = sleep_stages.loc[
                    sleep_stages["local_time"] == sleep_stages["local_time"].min(),
                    "sleep_start_day_in_study",
                ].iloc[0]
                best_guess: pd.Timestamp = (
                    min_time - pd.Timedelta(day_of_min_time - 1)
                ).normalize()

            else:
                heart_rate = self.load_heart_rate(user_id=user_id, **kwargs)
                # one is_weekend value per study day (majority vote in case of noise)
                per_day = heart_rate.groupby("day_in_study")["is_weekend"].agg(
                    lambda s: s.mode().iat[0]
                )
                days = per_day.index.to_numpy() - 1
                observed = per_day.to_numpy().astype(bool)

                anchor = pd.Timestamp(2022, 1, 1)
                scores = []
                for k in range(7):
                    start = anchor + pd.Timedelta(days=k)
                    dow = (start.dayofweek + days) % 7  # Mon=0 ... Sun=6
                    scores.append(((dow >= 5) == observed).mean())

                k_best = int(np.argmax(scores))
                if scores[k_best] < 1:
                    print(
                        f"warning: {user_id} best weekend match only {scores[k_best]:.0%}"
                    )
                best_guess = anchor + pd.Timedelta(days=k_best)
            self.start_dates[user_id] = best_guess
        return self.start_dates[user_id]

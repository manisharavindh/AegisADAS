import csv
import os
from datetime import datetime

class TelemetryLogger:
    def __init__(
        self,
        log_file="data/logs/drowsiness_log.csv"
    ):
        self.log_file = log_file

        os.makedirs(
            os.path.dirname(self.log_file),
            exist_ok=True
        )

        if not os.path.exists(self.log_file):
            with open(
                self.log_file,
                "w",
                newline=""
            ) as file:
                writer = csv.writer(file)

                writer.writerow(
                    [
                        "timestamp",
                        "ear",
                        "status"
                    ]
                )

    def log(
        self,
        ear,
        status
    ):
        timestamp = datetime.now().strftime(
            "%Y-%m-%d %H:%M:%S"
        )

        with open(
            self.log_file,
            "a",
            newline=""
        ) as file:
            writer = csv.writer(file)

            writer.writerow(
                [
                    timestamp,
                    round(ear, 4),
                    status
                ]
            )
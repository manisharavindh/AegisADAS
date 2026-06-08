"""
AegisADAS Analytics
Generates post-session summary reports.
"""

import json
import os


class SessionAnalytics:
    """
    Generates a comprehensive summary report when a monitoring session ends.
    """

    @staticmethod
    def generate_summary(session):
        """
        Generate and save a session summary.
        
        Args:
            session: Session object with all counters finalized
            
        Returns:
            dict: summary data
        """
        duration = session.duration_seconds
        total_frames = max(session.frame_count, 1)

        summary = {
            "session_id": session.session_id,
            "start_time": session.start_time.isoformat(),
            "end_time": session.end_time.isoformat() if session.end_time else None,
            "duration_seconds": round(duration, 1),
            "duration_formatted": SessionAnalytics._format_duration(duration),
            "total_frames": total_frames,

            "drowsiness": {
                "drowsy_frames": session.drowsy_frames,
                "drowsy_percentage": round(
                    (session.drowsy_frames / total_frames) * 100, 2
                ),
                "total_yawns": session.yawn_count,
                "total_blinks": session.blink_count,
            },

            "distraction": {
                "distracted_frames": session.distraction_frames,
                "distracted_percentage": round(
                    (session.distraction_frames / total_frames) * 100, 2
                ),
            },

            "alerts": {
                "total_alerts": session.alert_count,
                "alerts_per_minute": round(
                    session.alert_count / max(duration / 60, 0.1), 2
                ),
            },

            "time_in_state": {
                state: {
                    "seconds": round(secs, 1),
                    "percentage": round(
                        (secs / max(duration, 0.1)) * 100, 1
                    )
                }
                for state, secs in session._state_times.items()
            },

            "average_fps": round(total_frames / max(duration, 0.1), 1)
        }

        # Save summary
        summary_path = os.path.join(session.session_dir, "summary.json")
        with open(summary_path, "w") as f:
            json.dump(summary, f, indent=2)

        # Print summary to console
        SessionAnalytics._print_summary(summary)

        return summary

    @staticmethod
    def _format_duration(seconds):
        """Format seconds into HH:MM:SS."""
        mins = int(seconds // 60)
        secs = int(seconds % 60)
        hours = int(mins // 60)
        mins = mins % 60
        return f"{hours:02d}:{mins:02d}:{secs:02d}"

    @staticmethod
    def _print_summary(summary):
        """Pretty-print session summary to console."""
        print("\n" + "=" * 55)
        print("  AEGIS ADAS — SESSION SUMMARY")
        print("=" * 55)
        print(f"  Session:    {summary['session_id']}")
        print(f"  Duration:   {summary['duration_formatted']}")
        print(f"  Avg FPS:    {summary['average_fps']}")
        print(f"  Frames:     {summary['total_frames']}")
        print("-" * 55)

        d = summary["drowsiness"]
        print(f"  Drowsy:     {d['drowsy_percentage']}% of session")
        print(f"  Yawns:      {d['total_yawns']}")
        print(f"  Blinks:     {d['total_blinks']}")

        dis = summary["distraction"]
        print(f"  Distracted: {dis['distracted_percentage']}% of session")

        a = summary["alerts"]
        print(f"  Alerts:     {a['total_alerts']} ({a['alerts_per_minute']}/min)")

        print("-" * 55)
        print("  Time in State:")
        for state, data in summary["time_in_state"].items():
            bar_len = int(data["percentage"] / 5)
            bar = "█" * bar_len
            print(f"    {state:10s} {data['percentage']:5.1f}%  {bar}")

        print("=" * 55)
        print(f"  Summary saved: {summary['session_id']}/summary.json")
        print("=" * 55 + "\n")

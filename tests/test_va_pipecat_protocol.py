"""Contract tests for the ESPHome satellite wire protocol."""

from __future__ import annotations

import base64
import json
import sys
import unittest
from pathlib import Path

ADDON_ROOT = Path(__file__).resolve().parents[1] / "addons" / "pipecat_assist"
if ADDON_ROOT.is_dir():
    sys.path.insert(0, str(ADDON_ROOT))

from app.va_pipecat_protocol import (  # noqa: E402
    PROTOCOL_NAME,
    PROTOCOL_VERSION,
    VaPipecatProtocol,
)


def _never_terminal(*_texts: str) -> bool:
    return False


class VaPipecatProtocolTests(unittest.TestCase):
    def setUp(self):
        self.protocol = VaPipecatProtocol(_never_terminal)

    def rtvi(self, message_type: str, data: dict | None = None) -> dict:
        message = {"label": "rtvi-ai", "type": message_type}
        if data is not None:
            message["data"] = data
        return message

    def test_who_speaks_reaches_the_device_without_touching_the_turn(self):
        wire = json.loads(self.protocol.on_rtvi_message(self.rtvi("user-identity", {"text": "Ana, 83 %"})))
        self.assertEqual((wire["type"], wire["role"], base64.b64decode(wire["text_b64"]).decode()), ("transcript", "speaker", "Ana, 83 %"))
        self.assertNotIn("phase", wire)

    def test_hello_describes_the_pcm_contract(self):
        hello = json.loads(self.protocol.hello())
        self.assertEqual(hello["protocol"], PROTOCOL_NAME)
        self.assertEqual(hello["version"], PROTOCOL_VERSION)
        self.assertEqual(hello["audio"]["input_sample_rate"], 16000)
        self.assertEqual(hello["audio"]["output_sample_rate"], 24000)
        self.assertEqual(hello["follow_up_ms"], 30000)
        self.assertEqual(hello["playback_prebuffer_ms"], 300)

    def test_wake_starts_a_new_listening_turn(self):
        self.assertEqual(self.protocol.client_action('{"type":"wake"}'), "wake")
        self.assertTrue(self.protocol.active)
        self.assertEqual(self.protocol.turn_id, 1)
        self.assertEqual(self.protocol.current_phase, "listening")

    def test_talk_between_people_closes_even_in_the_middle_of_a_phrase(self):
        self.protocol.client_action('{"type":"wake"}')
        self.protocol.on_rtvi_message(self.rtvi("user-stopped-speaking"))
        self.protocol.stop_listening()
        closed = json.loads(self.protocol.on_rtvi_message(self.rtvi("user-started-speaking")))
        self.assertEqual((closed["type"], closed["reason"], self.protocol.current_phase), ("interrupt", "stopped", "idle"))
        self.assertIsNone(self.protocol.on_rtvi_message(self.rtvi("user-transcription", {"text": "", "final": True})))
        self.protocol.client_action('{"type":"wake"}')
        self.assertIsNotNone(self.protocol.on_rtvi_message(self.rtvi("user-started-speaking")))

    def test_pipeline_events_drive_deterministic_phases(self):
        self.protocol.client_action('{"type":"wake"}')
        thinking = json.loads(
            self.protocol.on_rtvi_message(self.rtvi("user-stopped-speaking"))
        )
        speaking = json.loads(
            self.protocol.on_rtvi_message(self.rtvi("bot-started-speaking"))
        )
        follow_up = json.loads(
            self.protocol.on_rtvi_message(self.rtvi("bot-stopped-speaking"))
        )
        self.assertEqual(thinking["phase"], "thinking")
        self.assertEqual(speaking["phase"], "speaking")
        self.assertEqual(follow_up["phase"], "listening")
        self.assertTrue(follow_up["follow_up"])

    def test_transcripts_are_utf8_safe(self):
        polish_text = "Za\u017c\u00f3\u0142\u0107 g\u0119\u015bl\u0105"
        wire = json.loads(
            self.protocol.on_rtvi_message(
                self.rtvi(
                    "user-transcription",
                    {"text": polish_text, "final": True},
                )
            )
        )
        decoded = base64.b64decode(wire["text_b64"]).decode("utf-8")
        self.assertEqual(decoded, polish_text)
        self.assertEqual(wire["role"], "user")
        self.assertTrue(wire["final"])

    def test_duplicate_assistant_text_from_rtvi_observers_is_suppressed(self):
        first = self.protocol.on_rtvi_message(
            self.rtvi("bot-output", {"text": "Dzie\u0144 dobry."})
        )
        duplicate = self.protocol.on_rtvi_message(
            self.rtvi("bot-tts-text", {"text": "Dzie\u0144 dobry."})
        )

        self.assertIsNotNone(first)
        self.assertIsNone(duplicate)
        self.assertEqual(self.protocol.assistant_segments, ["Dzie\u0144 dobry."])

    def test_assistant_word_stream_is_emitted_as_a_cumulative_phrase(self):
        words = [
            "To",
            "jest",
            "odpowied\u017a",
            "wysy\u0142ana",
            "pe\u0142nymi",
            "frazami",
        ]
        for word in words[:-1]:
            self.assertIsNone(
                self.protocol.on_rtvi_message(self.rtvi("bot-output", {"text": word}))
            )

        message = json.loads(
            self.protocol.on_rtvi_message(self.rtvi("bot-output", {"text": words[-1]}))
        )
        decoded = base64.b64decode(message["text_b64"]).decode("utf-8")
        self.assertEqual(decoded, " ".join(words))
        self.assertFalse(message["final"])

    def test_higher_priority_output_does_not_replay_a_completed_transcription(self):
        sentence = "Czesc, tak, slysze cie bardzo dobrze."
        self.protocol.on_rtvi_message(
            self.rtvi("bot-transcription", {"text": sentence})
        )
        for text in ("Czesc,", "tak,", "slysze", "cie bardzo", "dobrze."):
            self.protocol.on_rtvi_message(self.rtvi("bot-output", {"text": text}))
        self.assertEqual(self.protocol.assistant_text, sentence)

    def test_word_boundaries_are_not_merged_as_character_overlap(self):
        for text in ("W", "czym", "moge", "pomoc?"):
            self.protocol.on_rtvi_message(self.rtvi("bot-output", {"text": text}))
        self.assertEqual(self.protocol.assistant_text, "W czym moge pomoc?")

    def test_short_final_assistant_phrase_shares_message_with_follow_up(self):
        self.protocol.client_action('{"type":"wake"}')
        self.assertIsNone(
            self.protocol.on_rtvi_message(
                self.rtvi("bot-output", {"text": "Jasne, pomog\u0119"})
            )
        )

        message = json.loads(
            self.protocol.on_rtvi_message(self.rtvi("bot-stopped-speaking"))
        )
        decoded = base64.b64decode(message["text_b64"]).decode("utf-8")
        self.assertEqual(decoded, "Jasne, pomog\u0119")
        self.assertTrue(message["final"])
        self.assertEqual(message["phase"], "listening")
        self.assertTrue(message["follow_up"])

    def test_user_partial_transcripts_are_coalesced_until_a_phrase_boundary(self):
        self.assertIsNone(
            self.protocol.on_rtvi_message(
                self.rtvi(
                    "user-transcription",
                    {"text": "Jak b\u0119dzie", "final": False},
                )
            )
        )
        partial = json.loads(
            self.protocol.on_rtvi_message(
                self.rtvi(
                    "user-transcription",
                    {"text": "Jak b\u0119dzie dzi\u015b wieczorem", "final": False},
                )
            )
        )
        decoded = base64.b64decode(partial["text_b64"]).decode("utf-8")
        self.assertEqual(decoded, "Jak b\u0119dzie dzi\u015b wieczorem")

        final = json.loads(
            self.protocol.on_rtvi_message(
                self.rtvi(
                    "user-transcription",
                    {"text": "Jak b\u0119dzie dzi\u015b wieczorem?", "final": True},
                )
            )
        )
        decoded = base64.b64decode(final["text_b64"]).decode("utf-8")
        self.assertEqual(decoded, "Jak b\u0119dzie dzi\u015b wieczorem?")
        self.assertTrue(final["final"])

    def test_terminal_reply_enters_thanks_instead_of_follow_up(self):
        protocol = VaPipecatProtocol(lambda *_texts: True)
        protocol.client_action('{"type":"wake"}')
        protocol.on_rtvi_message(
            self.rtvi(
                "user-transcription",
                {"text": "Dzi\u0119kuj\u0119, koniec", "final": True},
            )
        )
        protocol.on_rtvi_message(
            self.rtvi("bot-output", {"text": "Do us\u0142yszenia."})
        )
        terminal = json.loads(
            protocol.on_rtvi_message(self.rtvi("bot-stopped-speaking"))
        )
        self.assertEqual(terminal["phase"], "thanks")
        self.assertTrue(terminal["terminal"])
        self.assertFalse(protocol.active)

    def test_stop_converts_pipeline_interrupt_to_terminal_idle(self):
        self.protocol.client_action('{"type":"wake"}')
        self.assertEqual(self.protocol.client_action('{"type":"stop"}'), "stop")
        message = json.loads(
            self.protocol.on_rtvi_message(self.rtvi("bot-interrupted"))
        )
        self.assertEqual(message["type"], "interrupt")
        self.assertEqual(message["reason"], "stopped")
        self.assertEqual(self.protocol.current_phase, "idle")

    def test_barge_in_interrupt_reopens_listening(self):
        self.protocol.client_action('{"type":"wake"}')
        self.protocol.on_rtvi_message(self.rtvi("bot-started-speaking"))
        message = json.loads(
            self.protocol.on_rtvi_message(self.rtvi("bot-interrupted"))
        )
        self.assertEqual(message["type"], "interrupt")
        self.assertEqual(message["reason"], "barge_in")
        self.assertEqual(self.protocol.current_phase, "listening")

    def test_tool_call_keeps_thinking_until_the_tool_finishes(self):
        self.protocol.client_action('{"type":"wake"}')
        self.protocol.on_rtvi_message(self.rtvi("user-stopped-speaking"))
        self.protocol.on_rtvi_message(
            self.rtvi(
                "llm-function-call-in-progress",
                {"tool_call_id": "ha-1"},
            )
        )

        self.assertIsNone(
            self.protocol.on_rtvi_message(self.rtvi("bot-stopped-speaking"))
        )
        self.assertEqual(self.protocol.current_phase, "thinking")

        self.protocol.on_rtvi_message(
            self.rtvi(
                "llm-function-call-stopped",
                {"tool_call_id": "ha-1", "cancelled": False},
            )
        )
        follow_up = json.loads(
            self.protocol.on_rtvi_message(self.rtvi("bot-stopped-speaking"))
        )
        self.assertEqual(follow_up["phase"], "listening")
        self.assertTrue(follow_up["follow_up"])

    def test_hello_uses_runtime_timing_settings(self):
        protocol = VaPipecatProtocol(
            _never_terminal,
            follow_up_ms=12000,
            follow_up_open_delay_ms=150,
            wake_open_delay_ms=50,
            playback_prebuffer_ms=180,
        )
        hello = json.loads(protocol.hello())
        self.assertEqual(hello["follow_up_ms"], 12000)
        self.assertEqual(hello["follow_up_open_delay_ms"], 150)
        self.assertEqual(hello["wake_open_delay_ms"], 50)
        self.assertEqual(hello["playback_prebuffer_ms"], 180)


class ListeningWindowTests(unittest.TestCase):
    """Noises must not keep the microphone open, nor cut whoever is about to speak."""

    def setUp(self):
        self.t = 100.0
        self.p = VaPipecatProtocol(_never_terminal, follow_up_ms=2000, follow_up_open_delay_ms=700, clock=lambda: self.t)
        self.p.client_action('{"type":"wake"}')

    def send(self, message_type, **data):
        wire = self.p.on_rtvi_message({"label": "rtvi-ai", "type": message_type, "data": data})
        return json.loads(wire) if wire else None

    def noise(self):
        self.send("user-started-speaking")
        self.send("user-stopped-speaking")
        return self.send("user-transcription", text="", final=True)

    def reply(self, text):
        self.send("user-started-speaking")
        self.send("user-stopped-speaking")
        self.send("user-transcription", text="Hola.", final=True)
        self.send("bot-started-speaking")
        self.send("bot-output", text=text)
        return self.send("bot-stopped-speaking")

    def test_a_noise_right_after_waking_keeps_listening(self):
        self.t += 1
        self.assertEqual(self.noise()["phase"], "listening")
        self.assertAlmostEqual(self.p.seconds_left(), 7)

    def test_noises_do_not_extend_the_window(self):
        self.reply("Hecho.")
        self.t += 1
        self.assertEqual(self.noise()["phase"], "listening")
        self.t += 2
        self.assertEqual(self.noise(), {"type": "interrupt", "reason": "stopped", "turn_id": 1})
        self.assertEqual(self.p.current_phase, "idle")

    def test_it_closes_when_the_time_is_over_after_a_noise(self):
        self.reply("Hecho.")
        self.noise()
        self.assertIsNone(self.send("close-if-silent"))
        self.t += 3
        self.assertEqual(self.send("close-if-silent")["reason"], "stopped")
        self.assertIsNone(self.send("close-if-silent"))

    def test_somebody_speaking_at_the_end_of_the_window_is_not_cut(self):
        self.reply("Hecho.")
        self.noise()
        self.t += 2.5
        self.send("user-started-speaking")
        self.t += 1
        self.assertIsNone(self.send("close-if-silent"))
        self.send("user-stopped-speaking")
        self.assertIsNone(self.send("close-if-silent"))

    def test_a_late_noise_transcript_does_not_touch_the_words_that_follow(self):
        self.send("user-started-speaking")
        self.send("user-stopped-speaking")
        self.send("user-started-speaking")
        self.t += 20
        self.assertIsNone(self.send("user-transcription", text="", final=True))
        self.send("user-stopped-speaking")
        self.assertEqual(self.p.current_phase, "thinking")

    def test_the_cancelled_answer_starting_late_does_not_keep_it_thinking(self):
        self.noise()
        self.send("bot-llm-started")
        self.t += 9
        self.assertEqual(self.send("close-if-silent")["reason"], "stopped")

    def test_it_waits_for_the_answer_a_noise_cut_even_out_of_time(self):
        self.reply("Hecho.")
        self.t += 9
        self.send("user-started-speaking")
        self.send("user-stopped-speaking")
        self.p.owe_answer()
        self.assertIsNone(self.send("user-transcription", text="", final=True))
        self.assertEqual(self.p.current_phase, "thinking")
        self.assertIsNone(self.send("close-if-silent"))
        self.assertEqual(self.send("bot-started-speaking")["phase"], "speaking")
        self.assertFalse(self.p.answer_owed)

    def test_a_question_waits_longer_for_its_answer(self):
        self.assertEqual(self.reply("¿Cuál de las dos?")["follow_up_ms"], 8000)
        self.assertEqual(self.reply("Hecho.")["follow_up_ms"], 2000)

    def test_no_window_means_no_window_even_after_a_question(self):
        self.p.follow_up_ms = 0
        self.assertEqual(self.reply("¿Cuál?")["follow_up_ms"], 0)


if __name__ == "__main__":
    unittest.main()

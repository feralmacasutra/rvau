"""Engine process API: FastAPI REST + one WebSocket event stream (Phase 5).

The UI never imports torch or touches audio devices; it talks to this
process over 127.0.0.1 so a crash or a long GPU job cannot freeze it.
"""

from django.apps import AppConfig


class CompanionConfig(AppConfig):
    default_auto_field = "django.db.models.BigAutoField"
    name = "companion"
    verbose_name = "Persistent Digital Being"

    def ready(self) -> None:
        from companion.engine.pulse import (
            should_autostart_pulse,
            start_pulse_background_thread,
        )

        if should_autostart_pulse():
            start_pulse_background_thread()

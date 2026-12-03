from django.apps import AppConfig
from django.core import checks


@checks.register(checks.Tags.files)
def check_live_shelf_files(app_configs, **kwargs):
    """Fail `manage.py check` (and `runserver` startup checks) if any live Tier 1 shelf file is missing."""
    from companion.memory.shelf import check_all_live_shelves

    errors = []
    for entity_label, missing_path in check_all_live_shelves():
        errors.append(
            checks.Error(
                f"Missing required live Tier 1 shelf file for '{entity_label}': {missing_path}",
                hint=(
                    "Restore the missing live shelf file (or run materialize_starter_shelf explicitly "
                    "for a brand-new instance); load_shelf fails closed and will not silently boot on *.example.md."
                ),
                id="companion.E001",
            )
        )
    return errors


class CompanionConfig(AppConfig):
    default_auto_field = "django.db.models.BigAutoField"
    name = "companion"
    verbose_name = "Persistent Digital Being"

    def ready(self) -> None:
        from companion.engine.pulse import (
            should_autostart_pulse,
            start_pulse_background_thread,
        )
        from companion.memory.shelf import assert_live_shelves_present

        if should_autostart_pulse():
            assert_live_shelves_present()
            start_pulse_background_thread()

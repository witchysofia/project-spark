from django.apps import AppConfig
from django.core import checks


@checks.register(checks.Tags.files)
def check_live_shelf_files(app_configs, **kwargs):
    """Fail `manage.py check` (and `runserver` startup checks) if any live Tier 1 shelf file is missing."""
    from companion.memory.shelf import check_all_live_shelves
    from companion.memory.shelf_policy import validate_all_live_shelf_policies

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
    for policy_err in validate_all_live_shelf_policies():
        errors.append(
            checks.Error(
                f"Invalid shelf write policy: {policy_err}",
                hint="Reconcile config/shelf_policy.json against live shelf files and companion.json flags.",
                id="companion.E002",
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
        from companion.memory.shelf_policy import ShelfPolicyError, validate_all_live_shelf_policies

        if should_autostart_pulse():
            assert_live_shelves_present()
            policy_errs = validate_all_live_shelf_policies()
            if policy_errs:
                raise ShelfPolicyError(
                    "Refusing to start with invalid config/shelf_policy.json:\n- "
                    + "\n- ".join(policy_errs)
                )
            start_pulse_background_thread()

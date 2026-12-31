import os
import tempfile
import unittest

from pathlib import Path
from unittest.mock import patch

from ai_engine.repository.registry_config import (
    create_project_registry,
    PERSISTENCE_SETTING,
)

from ai_engine.repository.project_registry import (
    ProjectRegistry,
    RegistryError,
)

from ai_engine.repository.persistent_registry import (
    PersistentProjectRegistry,
)


class RegistryConfigurationTests(unittest.TestCase):

    def setUp(self):

        self.temporary = tempfile.TemporaryDirectory()

        self.addCleanup(self.temporary.cleanup)

        self.home = Path(self.temporary.name)

        home_patch = patch.object(
            Path,
            "home",
            return_value=self.home,
        )

        home_patch.start()

        self.addCleanup(home_patch.stop)

    def create(self, enabled):

        with patch.dict(
            os.environ,
            {PERSISTENCE_SETTING: enabled},
        ):

            registry = create_project_registry()

        self.addCleanup(registry.close)

        return registry

    def test_default_storage_is_temporary(self):

        with patch.dict(os.environ):

            os.environ.pop(
                PERSISTENCE_SETTING,
                None,
            )

            registry = create_project_registry()

        self.addCleanup(registry.close)

        self.assertIs(type(registry), ProjectRegistry)

        self.assertFalse(
            (self.home / ".local").exists()
        )

    def test_explicit_disable_preserves_temporary_mode(self):

        registry = self.create("0")

        self.assertIs(type(registry), ProjectRegistry)

    def test_explicit_persistence_restores_project(self):

        registry = self.create("1")

        self.assertIsInstance(
            registry,
            PersistentProjectRegistry,
        )

        original = registry.register(
            "Calculator",
            [
                (
                    "calculator.py",
                    b"def add(a, b):\n    return a + b\n",
                ),
            ],
        )

        registry.close()

        restored = self.create("1")

        self.assertEqual(
            restored.list_projects(),
            (original,),
        )

    def test_invalid_configuration_rejected(self):

        with self.assertRaises(RegistryError):
            self.create("invalid")

    def test_symlink_parent_rejected(self):

        destination = self.home / "external"

        destination.mkdir(mode=0o700)

        (self.home / ".local").symlink_to(
            destination,
            target_is_directory=True,
        )

        with self.assertRaises(RegistryError):
            self.create("1")

    def test_insecure_application_directory_rejected(self):

        directory = (
            self.home
            / ".local/share/neurorepair"
        )

        directory.mkdir(parents=True)
        directory.chmod(0o755)

        with self.assertRaises(RegistryError):
            self.create("1")

    def test_storage_failure_does_not_fall_back(self):

        registry = self.create("1")
        registry.close()

        directory = (
            self.home
            / ".local/share/neurorepair/projects"
        )

        (directory / "unexpected.txt").write_text(
            "Invalid storage entry."
        )

        with self.assertRaises(RegistryError):
            self.create("1")


if __name__ == "__main__":
    unittest.main()

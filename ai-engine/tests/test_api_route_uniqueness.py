import unittest

from fastapi.routing import APIRoute

from api_server import app


class TestAPIRouteUniqueness(unittest.TestCase):

    def test_unique_method_and_path(self):

        observed = set()

        for route in app.routes:

            if not isinstance(route, APIRoute):
                continue

            for method in route.methods:

                key = (method, route.path)

                self.assertNotIn(
                    key,
                    observed,
                    f"Duplicate API route: {key}"
                )

                observed.add(key)


if __name__ == "__main__":
    unittest.main()

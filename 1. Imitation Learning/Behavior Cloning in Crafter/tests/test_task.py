import unittest
import utils

status = utils.checker.run_all_checks()


class TestTask(unittest.TestCase):
    pass


utils.checker.build_tests_from_status(TestTask, status)

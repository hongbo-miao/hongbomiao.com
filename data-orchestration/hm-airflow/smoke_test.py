from dags import greet, s3_download


class TestSmoke:
    def test_greet_runs_after_initials_and_time(self) -> None:
        assert greet.dag.get_task("greet").upstream_task_ids == {
            "get_time",
            "initials_group_function.get_initials",
        }

    def test_s3_download_renames_file_after_download(self) -> None:
        assert s3_download.dag.get_task("rename_file").upstream_task_ids == {
            "download_from_s3",
        }

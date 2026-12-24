import subprocess


class TestSmoke:
    def test_lists_aws_services(self) -> None:
        result = subprocess.run(
            ["prowler", "aws", "--list-services"],  # noqa: S607
            capture_output=True,
            text=True,
            check=True,
            timeout=120,
        )

        assert "- s3" in result.stdout

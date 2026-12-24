import asyncio
import runpy
from typing import Any

import pulumi


class AwsMocks(pulumi.runtime.Mocks):
    def new_resource(
        self,
        args: pulumi.runtime.MockResourceArgs,
    ) -> tuple[str, dict[str, Any]]:
        return f"{args.name}-id", args.inputs

    def call(self, args: pulumi.runtime.MockCallArgs) -> dict[str, Any]:
        return args.args


# Python 3.14 and newer no longer create an event loop on their own
asyncio.set_event_loop(asyncio.new_event_loop())
pulumi.runtime.set_mocks(AwsMocks())


class TestSmoke:
    @pulumi.runtime.test
    def test_creates_bucket(self) -> pulumi.Output[None]:
        bucket = runpy.run_path("__main__.py")["bucket"]

        def check_id(bucket_id: str) -> None:
            assert bucket_id == "hm-production-bucket-id"

        return bucket.id.apply(check_id)

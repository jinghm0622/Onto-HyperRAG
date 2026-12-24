"""Run the existing V3.5 suite, then verify only Onto-HyperRAG responses.

Default to an offline plan. Only the underlying runner's explicit --execute
option permits API use. The verifier never calls a provider.
"""

import argparse
import asyncio
import sys
from copy import copy
from pathlib import Path

from openai import OpenAIError

from reproduce import run_v35_e2e as runner
from reproduce.validate_v35_outputs import ONTO, run as validate, verification_code


def arguments(argv=None):
    parser = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    parser.add_argument("--align-requirements", action="store_true")
    own, other = parser.parse_known_args(argv)
    if {"--help", "-h"} & set(other):
        print("Optional --align-requirements adds source-bound qualitative requirement alignment.")
    args = runner.arguments(other)
    args.align_requirements = own.align_requirements
    return args


async def run(args):
    plan_args = copy(args)
    plan_args.execute = plan_args.statistics_only = False
    plan = await runner.run(plan_args)
    source = Path(plan["output"])
    align = getattr(args, "align_requirements", False)
    destination = source.parent / ("verified_aligned" if align else "verified") / args.stage
    code = verification_code(align)
    marker = destination / "validation_protocol.json"
    if marker.exists() and runner.load_json(marker)["code_sha256"] != code:
        raise ValueError("Verifier changed. Choose a separate output root before running the experiment.")
    # Keep this lock outside the raw-run folder, which has its own manifest.
    lock = source.parent.parent / (args.construction + "_" + destination.parent.name + "_code.json")
    if lock.exists() and runner.load_json(lock) != code:
        raise ValueError("Verifier changed since launch. Choose a new output root.")
    details = {"verification_method": ONTO, "verification_api_calls": 0,
               "align_requirements": align, "verified_output": str(destination)}
    runner.deploy.print_json(details)
    if not (args.execute or args.statistics_only):
        return {**plan, **details}
    if args.execute:
        if plan["missing_settings"]:
            raise ValueError("Missing API settings: " + ", ".join(plan["missing_settings"]))
        if not lock.exists():
            lock.parent.mkdir(parents=True, exist_ok=True)
            runner.write_json_atomic(lock, code)
        await runner.run(args)
    if code != verification_code(align):
        raise ValueError("Verifier changed during execution. Raw outputs are preserved.")
    result = validate(source, destination, align_requirements=align)
    runner.deploy.print_json(result)
    return result


if __name__ == "__main__":
    try:
        asyncio.run(run(arguments(sys.argv[1:])))
    except OpenAIError as error:
        runner.deploy.print_json(runner.deploy.provider_failure(error))
        raise SystemExit(1)

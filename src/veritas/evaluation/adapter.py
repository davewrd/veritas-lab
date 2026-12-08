import json
from dataclasses import asdict

from langchain_core.tools import BaseTool, StructuredTool

from veritas.auth_probe import check_database_authentication
from veritas.docker_tools import inspect_services, read_service_logs
from veritas.evaluation.scenario import (
    EnvironmentObservation,
    EvaluationScenario,
)


def build_evaluation_tools(
    scenario: EvaluationScenario,
) -> list[BaseTool]:
    environments = {
        "veritas-good": scenario.baseline,
        "veritas-failing": scenario.target,
    }

    def resolve_environment(
        environment: str,
    ) -> EnvironmentObservation:
        if environment not in environments:
            raise ValueError("environment is outside the lab scope")

        return environments[environment]

    def simulated_inspect_services(
        environment: str,
    ) -> str:
        try:
            observation = resolve_environment(environment)

            return json.dumps([asdict(service) for service in observation.services])
        except ValueError as exc:
            return json.dumps({"error": str(exc)})

    def simulated_read_service_logs(
        environment: str,
        service: str,
    ) -> str:
        try:
            observation = resolve_environment(environment)

            if service == "miniflux":
                logs = observation.application_logs
            elif service == "db":
                logs = observation.database_logs
            else:
                raise ValueError("Service is outside the lab scope")

            return json.dumps(
                {
                    "environment": environment,
                    "service": service,
                    "logs": logs[:8080],
                }
            )
        except ValueError as exc:
            return json.dumps({"error": str(exc)})

    def simulated_check_database_authentication(
        environment: str,
    ) -> str:
        try:
            observation = resolve_environment(environment)
        except ValueError:
            return json.dumps({"error": "Environment not allowed"})

        return json.dumps(
            {
                "environment": environment,
                "check": "configured_database_authentication",
                "result": observation.authentication,
                "credential_disclosed": False,
            }
        )

    return [
        StructuredTool.from_function(
            func=simulated_inspect_services,
            name=inspect_services.name,
            description=inspect_services.description,
            args_schema=inspect_services.args_schema,
        ),
        StructuredTool.from_function(
            func=simulated_read_service_logs,
            name=read_service_logs.name,
            description=read_service_logs.description,
            args_schema=read_service_logs.args_schema,
        ),
        StructuredTool.from_function(
            func=simulated_check_database_authentication,
            name=check_database_authentication.name,
            description=check_database_authentication.description,
            args_schema=check_database_authentication.args_schema,
        ),
    ]

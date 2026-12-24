"""LangChain's standard test suite wired against this provider.

Unit tests run anywhere; integration tests exercise the real on-device
model and require macOS 26+ with Apple Intelligence enabled.
"""

from typing import Type

import pytest
from langchain_core.language_models import BaseChatModel
from langchain_core.load import dumpd, load
from langchain_tests.integration_tests import ChatModelIntegrationTests
from langchain_tests.unit_tests import ChatModelUnitTests
from syrupy.assertion import SnapshotAssertion

from langchain_apple_foundation_models import ChatAppleFoundationModels


class TestChatAppleFoundationModelsUnit(ChatModelUnitTests):
    @property
    def chat_model_class(self) -> Type[ChatAppleFoundationModels]:
        return ChatAppleFoundationModels

    @pytest.mark.xfail(
        strict=True,
        reason=(
            "langchain-core refuses to load any class outside its own built-in mapping under "
            "allowed_objects='all', which this test hardcodes. test_serialization_round_trip "
            "below makes the same assertion with the class allowed explicitly."
        ),
    )
    def test_serdes(self, model: BaseChatModel, snapshot: SnapshotAssertion) -> None:
        super().test_serdes(model, snapshot)


class TestChatAppleFoundationModelsIntegration(ChatModelIntegrationTests):
    @property
    def chat_model_class(self) -> Type[ChatAppleFoundationModels]:
        return ChatAppleFoundationModels


def test_serialization_round_trip():
    model = ChatAppleFoundationModels(temperature=0.0, max_tokens=100, instructions="Be brief.")
    loaded = load(
        dumpd(model),
        valid_namespaces=["langchain_apple_foundation_models"],
        allowed_objects=[ChatAppleFoundationModels],
    )
    assert loaded.dict() == model.dict()

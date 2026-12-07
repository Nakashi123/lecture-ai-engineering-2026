"""Local tests of official Day7 Lambda. No AWS calls or credentials."""
import importlib.util
import io
import json
import os
import sys
import types
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

SOURCE = Path(__file__).with_name("index.py")
if not SOURCE.exists():
    SOURCE = Path(__file__).resolve().parents[2] / "simplechat/lambda/index.py"

class TestOffline(unittest.TestCase):
    def setUp(self):
        self.client = Mock()
        boto3 = types.ModuleType("boto3")
        boto3.client = Mock(return_value=self.client)
        config = types.ModuleType("botocore.config")
        config.Config = Mock
        exceptions = types.ModuleType("botocore.exceptions")
        class ClientError(Exception):
            pass
        exceptions.ClientError = ClientError
        self.stub = patch.dict(sys.modules, {
            "boto3": boto3,
            "botocore": types.ModuleType("botocore"),
            "botocore.config": config,
            "botocore.exceptions": exceptions,
        })
        self.stub.start()
        self.addCleanup(self.stub.stop)
        with patch.dict(os.environ, {"MODEL_ID":"us.amazon.nova-lite-v1:0","SHARED_BEDROCK_ROLE_ARN":""}):
            spec = importlib.util.spec_from_file_location("lambda_index", SOURCE)
            self.mod = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(self.mod)
        self.ctx = types.SimpleNamespace(invoked_function_arn="arn:aws:lambda:us-east-1:000000000000:function:test")
        self.client.invoke_model.return_value = {"body": io.BytesIO(json.dumps({
            "output":{"message":{"content":[{"text":"mock response"}]}},
            "usage":{"inputTokens":10,"outputTokens":3}
        }).encode())}

    def call(self, body):
        return self.mod.lambda_handler({"body":json.dumps(body)}, self.ctx)

    def test_valid_message(self):
        result = self.call({"message":"Hello","conversationHistory":[]})
        self.assertEqual(result["statusCode"],200)
        self.assertEqual(json.loads(result["body"])["response"],"mock response")
        self.assertEqual(self.client.invoke_model.call_args.kwargs["modelId"],"us.amazon.nova-lite-v1:0")

    def test_blank(self):
        self.assertEqual(self.call({"message":" "})["statusCode"],400)
        self.client.invoke_model.assert_not_called()

    def test_long_message(self):
        self.assertEqual(self.call({"message":"a"*4001})["statusCode"],400)
        self.client.invoke_model.assert_not_called()

    def test_invalid_history(self):
        self.assertEqual(self.call({"message":"Hello","conversationHistory":[{"role":"system","content":"x"}]})["statusCode"],400)
        self.client.invoke_model.assert_not_called()

    def test_history_limit(self):
        history = [{"role":role,"content":str(i)} for i in range(24) for role in ("user","assistant")]
        msg, result = self.mod.parse_request({"body":json.dumps({"message":"Hi","conversationHistory":history})})
        self.assertEqual(msg,"Hi")
        self.assertEqual(len(result),20)
        self.assertEqual(result[0]["role"],"user")

    def test_provider_failure(self):
        self.client.invoke_model.side_effect = RuntimeError("mock failure")
        result = self.call({"message":"Hello"})
        self.assertEqual(result["statusCode"],500)
        self.assertEqual(json.loads(result["body"])["error"],"Internal server error")

if __name__ == "__main__":
    unittest.main(verbosity=2)

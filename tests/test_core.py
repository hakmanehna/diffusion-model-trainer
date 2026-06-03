"""Tests for diffusion-model-trainer."""
import pytest
from diffusion_model_trainer import Pipeline, Config

class TestPipeline:
    def test_init(self):
        config = Config(device="cpu")
        pipeline = Pipeline(config=config, device="cpu")
        assert pipeline.config.device == "cpu"
    
    def test_run(self):
        config = Config(device="cpu")
        pipeline = Pipeline(config=config, device="cpu")
        result = pipeline.run("test_input")
        assert result["status"] == "completed"

if __name__ == "__main__":
    pytest.main([__file__, "-v"])

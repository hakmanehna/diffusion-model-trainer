"""Quick start for diffusion-model-trainer."""
from diffusion_model_trainer import Pipeline, Config
from diffusion_model_trainer.utils import setup_logging, get_device_info

def main():
    setup_logging("INFO")
    info = get_device_info()
    print(f"Device: {info.get('name', 'CPU')}")
    config = Config(batch_size=16, mixed_precision=True)
    pipeline = Pipeline(config=config)
    results = pipeline.run("sample_input")
    print(f"Status: {results['status']}, Time: {results['elapsed_seconds']:.3f}s")

if __name__ == "__main__":
    main()

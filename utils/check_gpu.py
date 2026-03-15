import torch

print("CUDA Available:", torch.cuda.is_available())

if torch.cuda.is_available():
    print("GPU Name:", torch.cuda.get_device_name(0))
    print("CUDA Version:", torch.version.cuda)
    print("GPU Count:", torch.cuda.device_count())
    props = torch.cuda.get_device_properties(0)
    print(f"Total GPU memory: {props.total_memory / (1024**3):.2f} GB")
    # GPU memory test (small allocation)
    try:
        x = torch.rand(1000, 1000, device="cuda")
        y = x @ x.T
        torch.cuda.synchronize()
        print("GPU allocation test: OK", tuple(y.shape))
    except Exception as e:
        print("GPU allocation test: FAILED")
        raise


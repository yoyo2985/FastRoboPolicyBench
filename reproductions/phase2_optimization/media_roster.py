"""Common FP32 eager backend for illustrative matched-batch operation media."""
import torch
from reproductions.acceleration_methods.evaluate_roster import main

if __name__=='__main__':
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    main()

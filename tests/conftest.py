import os

# as on the robot: one BLAS thread (set before NumPy is imported). More are slower on a busy computer.
os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')

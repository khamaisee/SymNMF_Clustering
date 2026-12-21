from setuptools import setup, Extension

# Build configuration for the C extension module
module = Extension(
    'symnmfmodule', 
    sources=['symnmfmodule.c', 'symnmf.c']
)

setup(
    name='symnmfmodule',
    version='1.0',
    description='C implementation of symnmf logic',
    ext_modules=[module]
)

from setuptools import setup, find_packages

with open("README.md", "r", encoding="utf-8") as fh:
    long_description = fh.read()

setup(
    name="GrokOOD",                    # Package name
    version="0.1.0",                      # Version
    author="Wenjie Yang",                   # Author name
    author_email="wenjiey012@gmail.com",
    description="GrokOOD: A Benchmark for Out-of-Distribution Generalization in Remote Sensing Object Detection",  # 简短描述
    long_description=long_description,    # Read from README.md
    long_description_content_type="text/markdown",
    url="https://github.com/blackantywj/GrokOOD",  # Project URL
    packages=find_packages(where="src"),  
    package_dir={"": "src"},              
    classifiers=[                       
        "Programming Language :: Python :: 3",
        "License :: OSI Approved :: MIT License",
        "Operating System :: OS Independent",
    ],
    python_requires=">=3.8",              # Python version requirement
    install_requires=[                     # required dependencies
        # "requests>=2.25.0",  
    ],
    extras_require={                       
        "dev": [
            "pytest>=6.0",
            "pytest-cov>=2.0",
        ],
    },
    entry_points={                        
        "console_scripts": [
            "my_command=GrokOOD.core:main",  
        ],
    },
)
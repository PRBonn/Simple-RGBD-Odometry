.PHONY: cpp

editable:
	@pip install scikit-build-core pyproject_metadata pathspec pybind11 ninja cmake
	@pip install --no-build-isolation -ve ./python/

clean:
	rm -rf build/
	rm -rf build_python/
	rm -rf python/build/

install:
	@pip install -U --verbose ./python/

uninstall:
	@pip -v uninstall rgbd_odom

cpp:
	@cmake -Bbuild cpp/rgbd_odom/
	@cmake --build build -j$(nproc --all)

clean_experiments:
	rm -rf results/* tum_evaluation/*

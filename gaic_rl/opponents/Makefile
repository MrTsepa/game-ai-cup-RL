CXX = g++
CXXFLAGS = -O2 -std=c++17 -shared -fPIC

UNAME := $(shell uname)
ifeq ($(UNAME), Darwin)
  EXT = .dylib
else
  EXT = .so
endif

all: s3$(EXT)

s3$(EXT): s3_lib.cpp json.hpp
	$(CXX) $(CXXFLAGS) -o $@ s3_lib.cpp

clean:
	rm -f *.dylib *.so

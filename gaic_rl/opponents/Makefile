CXX = g++
CXXFLAGS = -O2 -std=c++17 -shared -fPIC

UNAME := $(shell uname)
ifeq ($(UNAME), Darwin)
  EXT = .dylib
else
  EXT = .so
endif

all: s1$(EXT) s2$(EXT) s3$(EXT) s5$(EXT) s10$(EXT) s18$(EXT)

s1$(EXT): s1_lib.cpp json.hpp
	$(CXX) $(CXXFLAGS) -o $@ s1_lib.cpp

s2$(EXT): s2_lib.cpp json.hpp
	$(CXX) $(CXXFLAGS) -o $@ s2_lib.cpp

s3$(EXT): s3_lib.cpp json.hpp
	$(CXX) $(CXXFLAGS) -o $@ s3_lib.cpp

s5$(EXT): s5_lib.cpp json.hpp
	$(CXX) $(CXXFLAGS) -o $@ s5_lib.cpp

s10$(EXT): s10_lib.cpp json.hpp
	$(CXX) $(CXXFLAGS) -o $@ s10_lib.cpp

s18$(EXT): s18_lib.cpp json.hpp
	$(CXX) $(CXXFLAGS) -o $@ s18_lib.cpp

clean:
	rm -f *.dylib *.so

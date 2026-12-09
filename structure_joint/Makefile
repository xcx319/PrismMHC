CXX ?= g++
CXXFLAGS ?= -O3 -shared -fPIC -std=c++17

all: libfastgeom.so

libfastgeom.so: fast_geom_cpp.cpp
	$(CXX) $(CXXFLAGS) -o $@ $<

clean:
	rm -f libfastgeom.so

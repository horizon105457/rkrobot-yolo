CXX ?= c++
PKG_CONFIG ?= pkg-config
GST_PACKAGES = gstreamer-video-1.0 gstreamer-allocators-1.0

test-input-layout: test_input_layout.cpp ../app/input_layout.hpp ../app/frame_json.hpp
	$(CXX) $(CPPFLAGS) $(CXXFLAGS) -std=c++17 -Wall -Wextra -Werror \
	    $(shell $(PKG_CONFIG) --cflags $(GST_PACKAGES)) $< $(LDFLAGS) \
	    $(shell $(PKG_CONFIG) --libs $(GST_PACKAGES)) -o $@

check: test-input-layout
	./test-input-layout

.PHONY: check

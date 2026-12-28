CXX ?= g++
PKG_CONFIG ?= pkg-config
PKGS = gstreamer-video-1.0 gstreamer-allocators-1.0 gstreamer-app-1.0 librga yaml-cpp
CPPFLAGS += $(shell $(PKG_CONFIG) --cflags $(PKGS))
CXXFLAGS += -std=c++17 -Wall -Wextra
LDLIBS += $(shell $(PKG_CONFIG) --libs $(PKGS)) -lrknnrt -ldl -pthread

all: rkrobot-yolo
rkrobot-yolo: app/yolo_app.cpp app/input_layout.hpp app/frame_json.hpp app/metadata.hpp
	$(CXX) $(CPPFLAGS) $(CXXFLAGS) $(LDFLAGS) $< $(LDLIBS) -o $@
install: all
	install -Dm755 rkrobot-yolo $(DESTDIR)/usr/bin/rkrobot-yolo
	install -Dm644 config.yaml $(DESTDIR)/etc/rkrobot-yolo/config.yaml
	install -Dm644 rkrobot-yolo.service $(DESTDIR)/usr/lib/systemd/system/rkrobot-yolo.service
	install -Dm644 20-rkrobot-yolo.preset $(DESTDIR)/usr/lib/systemd/system-preset/20-rkrobot-yolo.preset
.PHONY: all install

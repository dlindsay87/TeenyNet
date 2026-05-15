# Directories
SRC_DIR := src
INC_DIR := include
BUILD_DIR := build

# Source files and output
SRCS := $(shell find $(SRC_DIR) -name '*.c')
OBJS := $(patsubst $(SRC_DIR)/%.c, $(BUILD_DIR)/%.o, $(SRCS))
DEPS := $(OBJS:.o=.d)

# Include flags for each subdir in include/
INC_PATHS := $(shell find $(INC_DIR) -type d)
INC_FLAGS := $(addprefix -I, $(INC_PATHS))
# $(shell sdl2-config --cflags)

# Compiler and flags
CXX := gcc -mavx2 -mfma
CXX_FLAGS := -std=c11 -Wall

COMP_FLAGS := -ggdb3 -c
DEP_FLAGS = -MMD -MP -MF $(@:.o=.d)
LIB_FLAGS := -lm

TARGET := teeny

.PHONY: all clean

# Default rule
all: $(TARGET)

$(TARGET): $(OBJS)
	@echo "Linking $@..."
	@$(CXX) $^ $(LIB_FLAGS) -o $@
	
# Compile source files to objects
$(BUILD_DIR)/%.o: $(SRC_DIR)/%.c
	@mkdir -p $(@D)
	@echo "Compiling $< -> $@..."
	@$(CXX) $(CXX_FLAGS) $(INC_FLAGS) $(COMP_FLAGS) $(DEP_FLAGS) $< -o $@

-include $(DEPS)

# Clean up build files
clean:
	rm -rf $(BUILD_DIR) $(TARGET)

val:
	valgrind --leak-check=full --track-origins=yes --log-file="valgrind_log.txt" -s ./$(TARGET)
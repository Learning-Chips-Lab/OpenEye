# This file is part of the OpenEye project.
# © Fachhochschule Dortmund – University of Applied Sciences and Arts (until 2025), Universität Duisburg-Essen (since 2025).
# SPDX-License-Identifier: SHL-2.1
# For more details, see the LICENSE file in the root directory of this project.
import logging
import subprocess
import os
from unittest import case
os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
import tempfile
import math
import tensorflow as tf

logger = logging.getLogger("cocotb")

def create_net(layer_mode, filters, kernelsize_x, kernelsize_y, inputsize_x, inputsize_y, strides, channels, outputsize):
    """Create a TensorFlow/Keras neural network layer based on the specified configuration.

    Constructs a Keras Sequential model containing the requested layer type with the
    given parameters. Supports various layer types including convolution, depthwise
    convolution, fully connected (dense), and pooling layers.

    Args:
        layer_mode (str): Type of net to create. Supported values:
            - "Convolution": Legacy two-layer convolution model
            - "Convolution_Single": One 2D convolution layer (no write-back)
            - "Convolution_Stack": Two stacked 2D convolution layers (exercises
              the interlayer psum->iact write-back)
            - "Depthwise_Convolution": Depthwise 2D convolution layer
            - "FC": Fully connected (Dense) layer
            - "Conv_Pool": Conv2D with 2x2 max pooling as the last layer
            - "Conv_Pool_Conv", "Conv_Pool_Conv_Pool_Conv": pooling between Conv2D layers
            - "Conv_Conv_Pool_FC": one VGG block (two Conv2D, pooling) and a Dense layer
            - "Pool_Concat": two branches with pooling, joined for another Conv2D
            - "Concat_Pool": two branches, pooling behind the concatenation, another Conv2D
            - "MaxPooling": Conv2D, 2x2 max pooling, Dense
            - "AveragePooling": as "MaxPooling" with 4x4 average pooling (not supported by the hardware yet)
            - "MNIST", "MLP", "VGG-16", "SqueezeNet", "AlexNet": complete networks. MNIST_ALPHA, VGG_INPUT_SIZE, VGG_ALPHA,
              MLP_UNITS, SQUEEZENET_INPUT_SIZE, SQUEEZENET_ALPHA, ALEXNET_INPUT_SIZE and ALEXNET_ALPHA
              scale them down for short simulations
        filters (int): Number of output filters/channels for convolution layers
        kernelsize (int): Size of the convolution kernel (assumes square kernel)
        inputsize_x (int): Width of the input tensor
        inputsize_y (int): Height of the input tensor
        strides (int or tuple): Stride value(s) for convolution operations
        channels (int): Number of input channels
        outputsize (int): Number of output units for fully connected layers

    Returns:
        tf.keras.models.Sequential: Compiled Keras Sequential model containing the
            specified layer(s). The model is compiled with Adam optimizer and
            sparse categorical crossentropy loss.

    Note:
        - All convolution layers use "same" padding
        - Max pooling is done by the conv layer before it, right after the quantization
        - Invalid layer_mode values will log an error and return an empty model
    """
    logger.debug("Start compiling.")
    # Deterministic weight initialization when a seed is provided. Without
    # this, Keras draws fresh random weights every run, which makes GEMM/Dense
    # layer tests non-reproducible (a given run may pass or fail purely on the
    # random draw). Set OPENEYE_LAYER_SEED to fix the weights across runs.
    _seed = os.environ.get("OPENEYE_LAYER_SEED")
    if _seed is not None:
        import numpy as np
        tf.keras.utils.set_random_seed(int(_seed))
        np.random.seed(int(_seed))
    model = tf.keras.models.Sequential()
    match layer_mode:
        case "Convolution_Single":
            padding = os.environ.get("PADDING", "same")
            model.add(tf.keras.layers.Conv2D(filters, (kernelsize_x, kernelsize_y), padding=padding, input_shape=(inputsize_x, inputsize_y, channels), strides=strides))
        case "Convolution":
            #model.add(tf.keras.layers.Conv2D(filters, (kernelsize_x, kernelsize_y), padding="same", input_shape=(inputsize_x, inputsize_y, channels), strides = strides))
            #model.add(tf.keras.layers.Conv2D(filters, (3, 3), padding="same", input_shape=(inputsize_x, inputsize_y, filters), strides = 1))
            #model.add(tf.keras.layers.Conv2D(filters, (kernelsize_x, kernelsize_y), padding="same", input_shape=(inputsize_x, inputsize_y, filters), strides = strides))
            #model.add(tf.keras.layers.Conv2D(filters, (kernelsize_x, kernelsize_y), padding="same", input_shape=(inputsize_x, inputsize_y, filters), strides = strides))
            #model.add(tf.keras.layers.Conv2D(filters, (kernelsize_x, kernelsize_y), padding="same", input_shape=(64, 4, filters), strides = 1))
            model.add(tf.keras.layers.Conv2D(filters, (kernelsize_x, kernelsize_y), padding="same", input_shape=(64, 4, filters), strides = 1))
            model.add(tf.keras.layers.Flatten())
            model.add(tf.keras.layers.Dense(units=outputsize, use_bias = True))

        case "Convolution_Stack":
            # Two stacked Conv2D layers. The first layer's psums are quantised
            # and written back into the iact buffer as the second layer's input,
            # so this mode exercises the interlayer psum->iact write-back that
            # "Convolution_Single" never reaches.
            model.add(tf.keras.layers.Conv2D(filters, (kernelsize_x, kernelsize_y), padding="same", input_shape=(inputsize_x, inputsize_y, channels), strides = strides))
            model.add(tf.keras.layers.Conv2D(filters, (kernelsize_x, kernelsize_y), padding="same", input_shape=(inputsize_x, inputsize_y, filters), strides = strides))
        case "Conv_Pool_Conv":
            # Conv, 2x2 max-pool, conv: the smallest net whose pooling output is
            # written back into the iact buffer and read by a conv layer, as in
            # the MNIST net, without its 28x28 input.
            model.add(tf.keras.layers.Conv2D(filters, (kernelsize_x, kernelsize_y), padding="same", input_shape=(inputsize_x, inputsize_y, channels), strides = strides))
            model.add(tf.keras.layers.MaxPooling2D(pool_size = (2, 2), strides=(2, 2), padding="valid"))
            model.add(tf.keras.layers.Conv2D(filters, (kernelsize_x, kernelsize_y), padding="same", input_shape=(math.ceil(inputsize_x/2), math.ceil(inputsize_y/2), filters), strides = strides))

        case "Conv_Pool":
            # Pooling behind the last conv layer: the pooled results go to the host.
            model.add(tf.keras.layers.Conv2D(filters, (kernelsize_x, kernelsize_y), padding="same", input_shape=(inputsize_x, inputsize_y, channels), strides = strides))
            model.add(tf.keras.layers.MaxPooling2D(pool_size = (2, 2), strides=(2, 2), padding="valid"))

        case "Conv_Conv_Pool_FC":
            # One VGG block: the first conv has no pooling, the second one has.
            model.add(tf.keras.layers.Conv2D(filters, (kernelsize_x, kernelsize_y), padding="same", input_shape=(inputsize_x, inputsize_y, channels), strides = strides))
            model.add(tf.keras.layers.Conv2D(filters, (kernelsize_x, kernelsize_y), padding="same", strides = strides))
            model.add(tf.keras.layers.MaxPooling2D(pool_size = (2, 2), strides=(2, 2), padding="valid"))
            model.add(tf.keras.layers.Flatten())
            model.add(tf.keras.layers.Dense(units=outputsize, use_bias = True))

        case "Pool_Concat" | "Concat_Pool":
            # As Concat_Block with pooling in both branches or behind the concatenation, as in
            # SqueezeNet. Max pooling works per channel, so both nets are the same for the hardware.
            inputs = tf.keras.Input(shape=(inputsize_x, inputsize_y, channels), name="input_layer")
            shared = tf.keras.layers.Conv2D(filters, (kernelsize_x, kernelsize_y), padding="same", name="shared_initial_conv2d")(inputs)
            branches = []
            for name, kernel in (("path_A", (kernelsize_x, kernelsize_y)), ("path_B", (1, 1))):
                branch = tf.keras.layers.Conv2D(filters, kernel, padding="same", name=f"{name}_conv2d")(shared)
                if layer_mode == "Pool_Concat":
                    branch = tf.keras.layers.MaxPooling2D((2, 2), strides=(2, 2), name=f"{name}_max_pooling2d")(branch)
                branches.append(branch)
            joined = tf.keras.layers.Concatenate(axis=-1, name="concat_paths")(branches)
            if layer_mode == "Concat_Pool":
                joined = tf.keras.layers.MaxPooling2D((2, 2), strides=(2, 2), name="joined_max_pooling2d")(joined)
            outputs = tf.keras.layers.Conv2D(filters, (kernelsize_x, kernelsize_y), padding="same", name="final_output_conv2d")(joined)
            model = tf.keras.Model(inputs=inputs, outputs=outputs)

        case "Concat_Block":
            inputs = tf.keras.Input(shape=(inputsize_x, inputsize_y, channels), name="input_layer")
            
            shared_conv = tf.keras.layers.Conv2D(
                filters, (kernelsize_x, kernelsize_y), 
                padding="same", strides=1, name="shared_initial_conv2d"
            )(inputs)
            
            path_a = tf.keras.layers.Conv2D(
                filters, (kernelsize_x, kernelsize_y), 
                padding="same", strides=strides, name="path_A_conv2d"
            )(shared_conv)
            
            path_b = tf.keras.layers.Conv2D(
                filters, (1, 1), 
                padding="same", strides=strides, name="path_B_conv2d"
            )(shared_conv)
                
            concatenated = tf.keras.layers.Concatenate(axis=-1, name="concat_paths")([path_a, path_b])
            
            final_conv = tf.keras.layers.Conv2D(
                filters, (kernelsize_x, kernelsize_y), 
                padding="same", strides=1, name="final_output_conv2d"
            )(concatenated)
            
            # Das Modell zusammensetzen
            model = tf.keras.Model(inputs=inputs, outputs=final_conv)
        
        case "Residual_Block":
            # 1. Input
            inputs = tf.keras.Input(shape=(inputsize_x, inputsize_y, channels), name="input_layer")
            
            # 2. First shared convolution
            shared_conv = tf.keras.layers.Conv2D(
                filters, (kernelsize_x, kernelsize_y), 
                padding="same", strides=1, name="shared_initial_conv2d"
            )(inputs)
            
            # 3. Two paths form the shared convolution
            
            # -- Pfad A (Hauptpfad) --
            path_a = tf.keras.layers.Conv2D(
                filters, (kernelsize_x, kernelsize_y), 
                padding="same", strides=strides, name="path_A1_main_conv2d"
            )(shared_conv)
            path_a = tf.keras.layers.Conv2D(
                filters, (kernelsize_x, kernelsize_y), 
                padding="same", strides=strides, name="path_A2_main_conv2d"
            )(path_a)
            
            # -- Pfad B (Skip-Connection / Shortcut) --
            # Da dieser Pfad aus der gemeinsamen Faltung entsteht, stimmt die Filteranzahl bereits.
            # Wir müssen nur eingreifen, falls die Dimension durch Strides verkleinert wurde.
            if strides != (1,1):
                path_b = tf.keras.layers.Conv2D(
                    filters, (1, 1), 
                    padding="same", strides=strides, name="path_B_shortcut_conv2d"
                )(shared_conv)
            else:
                # Kein Stride -> Pfad B reicht die Daten einfach 1:1 weiter
                path_b = shared_conv
                
            # 4. Beide Pfade zusammen addieren
            added = tf.keras.layers.Add(name="add_paths")([path_a, path_b])
            
            # 5. Weitere Faltung nach der Addition
            final_conv = tf.keras.layers.Conv2D(
                filters, (kernelsize_x, kernelsize_y), 
                padding="same", strides=1, name="final_output_conv2d"
            )(added)
            
            # Das Modell aus Input und letzter Schicht zusammensetzen
            model = tf.keras.Model(inputs=inputs, outputs=final_conv)
        
        case "Conv_Pool_Conv_Pool_Conv":
            # As Conv_Pool_Conv with a second pool/conv pair: catches state that
            # the first pooling pass leaves behind for the second, as in MNIST.
            model.add(tf.keras.layers.Conv2D(filters, (kernelsize_x, kernelsize_y), padding="same", input_shape=(inputsize_x, inputsize_y, channels), strides = strides))
            model.add(tf.keras.layers.MaxPooling2D(pool_size = (2, 2), strides=(2, 2), padding="valid"))
            model.add(tf.keras.layers.Conv2D(filters, (kernelsize_x, kernelsize_y), padding="same", input_shape=(math.ceil(inputsize_x/2), math.ceil(inputsize_y/2), filters), strides = strides))
            model.add(tf.keras.layers.MaxPooling2D(pool_size = (2, 2), strides=(2, 2), padding="valid"))
            model.add(tf.keras.layers.Conv2D(filters, (kernelsize_x, kernelsize_y), padding="same", input_shape=(math.ceil(inputsize_x/4), math.ceil(inputsize_y/4), filters), strides = strides))
        case "Depthwise_Convolution":
            model.add(tf.keras.layers.DepthwiseConv2D((kernelsize_x, kernelsize_y), padding="same", input_shape=(inputsize_x, inputsize_y, channels), strides = strides))
        case "GEMM":
            # Pure matrix multiplication C = A x B (+ bias), realized as a single
            # Dense layer. Combined with DATAFLOW="output_stationary" (or the
            # GemmMapper) it runs on the output-stationary GEMM datapath
            # (gemm_mode=1) instead of the row-stationary conv routing.
            model.add(tf.keras.layers.Dense(input_shape=(inputsize_x,), units=outputsize, use_bias=True))
        case "Conv_FC":
            x_axis = 7
            y_axis = 7
            channels = 16
            filters = 16
            model.add(tf.keras.layers.Conv2D(filters, (3, 3), padding="same", input_shape=(x_axis, y_axis, channels), strides = strides))
            model.add(tf.keras.layers.Flatten())
            output_size  = 10
            model.add(tf.keras.layers.Dense(units=output_size, use_bias = True))
        case "FC":
            #model.add(tf.keras.layers.Conv2D(filters, (kernelsize_x, kernelsize_y), padding="same", input_shape=(inputsize_x, inputsize_y, channels), strides = strides))
            #model.add(tf.keras.layers.MaxPooling2D(pool_size = (2, 2), strides=(2, 2), padding="valid"))
            #model.add(tf.keras.layers.Flatten())
            #model.add(tf.keras.layers.Dense(units=10, use_bias = True))
            #model.add(tf.keras.layers.Dense(units=outputsize, use_bias = True))
            model.add(tf.keras.layers.Dense(input_shape=(1,1,inputsize_x), units=outputsize, use_bias = True))
        case "MNIST":
            # MNIST_ALPHA scales the filters of the conv layers, but not the classes.
            alpha = float(os.environ.get("MNIST_ALPHA") or 1.0)
            conv_filters = max(4, 4 * round(16 * alpha / 4))  # chained conv layers need a multiple of 4 channels
            x_axis = 28
            y_axis = 28
            channels = 1
            filters = conv_filters
            pool_x_axis = 2
            pool_y_axis = 2
            
            model.add(tf.keras.layers.Conv2D(filters, (3, 3), padding="same", input_shape=(x_axis, y_axis, channels), strides = strides))
            model.add(tf.keras.layers.MaxPooling2D(pool_size = (pool_x_axis, pool_y_axis), strides=(pool_x_axis,pool_y_axis), padding="valid"))
            channels = filters
            x_axis   = math.ceil(x_axis/pool_x_axis)
            y_axis   = math.ceil(y_axis/pool_y_axis)
            filters  = conv_filters
            model.add(tf.keras.layers.Conv2D(filters, (3, 3), padding="same", input_shape=(x_axis, y_axis, channels), strides = strides))
            model.add(tf.keras.layers.MaxPooling2D(pool_size = (pool_x_axis, pool_y_axis), strides=(pool_x_axis,pool_y_axis), padding="valid"))
            channels = filters
            x_axis   = math.ceil(x_axis/pool_x_axis)
            y_axis   = math.ceil(y_axis/pool_y_axis)
            filters  = conv_filters
            model.add(tf.keras.layers.Conv2D(filters, (3, 3), padding="same", input_shape=(x_axis, y_axis, channels), strides = strides))
            model.add(tf.keras.layers.Flatten())
            output_size  = 10
            model.add(tf.keras.layers.Dense(units=output_size, use_bias = True))
            
        case "AveragePooling":
            x_axis = inputsize_x
            y_axis = inputsize_y

            model.add(tf.keras.layers.Conv2D(
                filters, 
                (3, 3), 
                padding="same",
                input_shape=(x_axis, y_axis, channels), 
                strides=strides
            ))

            pool_x_axis = 4
            pool_y_axis = 4
            model.add(tf.keras.layers.AveragePooling2D(
                pool_size=(pool_x_axis, pool_y_axis), 
                strides=(pool_x_axis, pool_y_axis), 
                padding="valid"
            ))
            model.add(tf.keras.layers.Flatten())
            model.add(tf.keras.layers.Dense(units=outputsize, use_bias = True))
                      
        case "MaxPooling":
            x_axis = inputsize_x
            y_axis = inputsize_y
            model.add(tf.keras.layers.Conv2D(
                filters, 
                (kernelsize_x, kernelsize_y),
                padding="same",
                input_shape=(x_axis, y_axis, channels), 
                strides=strides
            ))

            pool_x_axis = 2
            pool_y_axis = 2
            model.add(tf.keras.layers.MaxPooling2D(
                pool_size=(pool_x_axis, pool_y_axis), 
                strides=(pool_x_axis, pool_y_axis), 
                padding="valid"
            ))
            model.add(tf.keras.layers.Flatten())
            model.add(tf.keras.layers.Dense(units=outputsize, use_bias = True))
        case "VGG-16":
            alpha = float(os.environ.get("VGG_ALPHA", 0.25))
            inputsize_x = inputsize_y = int(os.environ.get("VGG_INPUT_SIZE", 224))
            channels = 4
            outputsize = 1000
            # Block 1
            model.add(tf.keras.layers.Conv2D(int(64 * alpha), (3, 3), activation='relu', padding='same', input_shape=(inputsize_x, inputsize_y, channels)))
            #model.add(tf.keras.layers.Conv2D(int(64 * alpha), (3, 3), activation='relu', padding='same'))
            model.add(tf.keras.layers.MaxPooling2D((2, 2), strides=(2, 2)))

            # Block 2
            model.add(tf.keras.layers.Conv2D(int(128 * alpha), (3, 3), activation='relu', padding='same'))
            model.add(tf.keras.layers.Conv2D(int(128 * alpha), (3, 3), activation='relu', padding='same'))
            model.add(tf.keras.layers.Conv2D(int(128 * alpha), (3, 3), activation='relu', padding='same'))
            model.add(tf.keras.layers.MaxPooling2D((2, 2), strides=(2, 2)))
            # Block 3
            model.add(tf.keras.layers.Conv2D(int(256 * alpha), (3, 3), activation='relu', padding='same'))
            model.add(tf.keras.layers.Conv2D(int(256 * alpha), (3, 3), activation='relu', padding='same'))
            model.add(tf.keras.layers.Conv2D(int(256 * alpha), (3, 3), activation='relu', padding='same'))
            #model.add(tf.keras.layers.Conv2D(int(256 * alpha), (3, 3), activation='relu', padding='same'))
            model.add(tf.keras.layers.MaxPooling2D((2, 2), strides=(2, 2)))

            # Block 4
            model.add(tf.keras.layers.Conv2D(int(512 * alpha), (3, 3), activation='relu', padding='same'))
            model.add(tf.keras.layers.Conv2D(int(512 * alpha), (3, 3), activation='relu', padding='same'))
            model.add(tf.keras.layers.Conv2D(int(512 * alpha), (3, 3), activation='relu', padding='same'))
            #model.add(tf.keras.layers.Conv2D(int(512 * alpha), (3, 3), activation='relu', padding='same'))
            model.add(tf.keras.layers.MaxPooling2D((2, 2), strides=(2, 2)))

            # Block 5
            model.add(tf.keras.layers.Conv2D(int(512 * alpha), (3, 3), activation='relu', padding='same'))
            model.add(tf.keras.layers.Conv2D(int(512 * alpha), (3, 3), activation='relu', padding='same'))
            #model.add(tf.keras.layers.Conv2D(int(512 * alpha), (3, 3), activation='relu', padding='same'))
            model.add(tf.keras.layers.Conv2D(int(512 * alpha), (3, 3), activation='relu', padding='same'))
            
            model.add(tf.keras.layers.MaxPooling2D((2, 2), strides=(2, 2)))

            # Classification Block
            model.add(tf.keras.layers.Flatten())
            model.add(tf.keras.layers.Dense(int(4096 * alpha), activation='relu', use_bias=True))
            model.add(tf.keras.layers.Dense(int(4096 * alpha), activation='relu', use_bias=True))
            # Outputsize (Anzahl der Klassen) skaliert standardmäßig nicht mit alpha
            model.add(tf.keras.layers.Dense(units=outputsize, activation='softmax', use_bias=True))
        case "AlexNet":
            # AlexNet with 2x2 instead of 3x3 max pooling, which gives the same sizes:
            # 227 -> conv1 55 -> 27 -> 13 -> 6. The 11x11 kernel needs CLUSTER_ROWS >= 4.
            # ALEXNET_ALPHA scales the filters and dense units, but not the classes.
            alpha = float(os.environ.get("ALEXNET_ALPHA", 0.25))
            size = int(os.environ.get("ALEXNET_INPUT_SIZE", 227))
            num_classes = 1000
            if size < 39:
                raise ValueError(f"ALEXNET_INPUT_SIZE={size} is too small: conv1 and three poolings need at least 39.")

            def _scaled(count: int) -> int:
                # Chained conv layers need a multiple of 4 channels.
                return max(4, 4 * round(count * alpha / 4))

            def _pool(name):
                return tf.keras.layers.MaxPooling2D((2, 2), strides=(2, 2), padding="valid", name=name)

            model.add(tf.keras.Input(shape=(size, size, 3), name="input_layer"))
            model.add(tf.keras.layers.Conv2D(_scaled(96), (11, 11), strides=(4, 4), padding="valid", activation="relu", name="conv2d_1"))
            model.add(_pool("max_pooling2d_1"))
            model.add(tf.keras.layers.Conv2D(_scaled(256), (5, 5), padding="same", activation="relu", name="conv2d_2"))
            model.add(_pool("max_pooling2d_2"))
            model.add(tf.keras.layers.Conv2D(_scaled(384), (3, 3), padding="same", activation="relu", name="conv2d_3"))
            model.add(tf.keras.layers.Conv2D(_scaled(384), (3, 3), padding="same", activation="relu", name="conv2d_4"))
            model.add(tf.keras.layers.Conv2D(_scaled(256), (3, 3), padding="same", activation="relu", name="conv2d_5"))
            model.add(_pool("max_pooling2d_5"))

            model.add(tf.keras.layers.Flatten())
            model.add(tf.keras.layers.Dense(_scaled(4096), activation="relu", name="dense_6"))
            model.add(tf.keras.layers.Dense(_scaled(4096), activation="relu", name="dense_7"))
            model.add(tf.keras.layers.Dense(num_classes, activation="softmax", name="dense_8"))
        case "SqueezeNet":
            # SqueezeNet 1.1 with 2x2 MaxPooling and configurable width multiplier alpha
            alpha = float(os.environ.get("SQUEEZENET_ALPHA", os.environ.get("ALPHA", 0.5)))
            num_classes = 16

            def _ch(c: int) -> int:
                return max(2, int(round(c * alpha)))

            def _fire_module(x, fire_id: int, squeeze_ch: int, expand_ch: int):
                s_ch = _ch(squeeze_ch)
                e_ch = _ch(expand_ch)
                squeeze = tf.keras.layers.Conv2D(
                    s_ch,
                    (1, 1),
                    padding="same",
                    strides=(1, 1),
                    activation="relu",
                    name=f"fire{fire_id}_squeeze_conv2d",
                )(x)
                expand_1x1 = tf.keras.layers.Conv2D(
                    e_ch,
                    (1, 1),
                    padding="same",
                    strides=(1, 1),
                    activation="relu",
                    name=f"fire{fire_id}_expand1x1_conv2d",
                )(squeeze)
                expand_3x3 = tf.keras.layers.Conv2D(
                    e_ch,
                    (3, 3),
                    padding="same",
                    strides=(1, 1),
                    activation="relu",
                    name=f"fire{fire_id}_expand3x3_conv2d",
                )(squeeze)
                return tf.keras.layers.Concatenate(
                    axis=-1, name=f"fire{fire_id}_concat"
                )([expand_1x1, expand_3x3])

            size = int(os.environ.get("SQUEEZENET_INPUT_SIZE", 224))
            inputs = tf.keras.Input(
                shape=(size, size, 4), name="input_layer"
            )

            # Stem: conv1 (3x3, stride 2 in SqueezeNet 1.1) + 2x2 MaxPool
            x = tf.keras.layers.Conv2D(
                _ch(64),
                (3, 3),
                padding="same",
                strides=(2, 2),
                activation="relu",
                name="stem_conv2d",
            )(inputs)
            x = tf.keras.layers.MaxPooling2D(
                pool_size=(2, 2), strides=(2, 2), padding="valid", name="pool1_max_pooling2d"
            )(x)

            # Fire2 & Fire3 -> 2x2 MaxPool
            x = _fire_module(x, fire_id=2, squeeze_ch=16, expand_ch=64)
            x = _fire_module(x, fire_id=3, squeeze_ch=16, expand_ch=64)
            x = tf.keras.layers.MaxPooling2D(
                pool_size=(2, 2), strides=(2, 2), padding="valid", name="pool3_max_pooling2d"
            )(x)

            # Fire4 & Fire5 -> 2x2 MaxPool
            x = _fire_module(x, fire_id=4, squeeze_ch=32, expand_ch=128)
            x = _fire_module(x, fire_id=5, squeeze_ch=32, expand_ch=128)
            x = tf.keras.layers.MaxPooling2D(
                pool_size=(2, 2), strides=(2, 2), padding="valid", name="pool5_max_pooling2d"
            )(x)

            # Fire6, Fire7, Fire8, Fire9
            x = _fire_module(x, fire_id=6, squeeze_ch=48, expand_ch=192)
            x = _fire_module(x, fire_id=7, squeeze_ch=48, expand_ch=192)
            x = _fire_module(x, fire_id=8, squeeze_ch=64, expand_ch=256)
            x = _fire_module(x, fire_id=9, squeeze_ch=64, expand_ch=256)

            # Final classifier conv10 (1x1)
            outputs = tf.keras.layers.Conv2D(
                num_classes,
                (1, 1),
                padding="same",
                strides=(1, 1),
                activation="relu",
                name="final_conv2d",
            )(x)

            model = tf.keras.Model(inputs=inputs, outputs=outputs)
        case "MLP":
            model.add(tf.keras.layers.Conv2D(int(16), (3, 3), activation='relu', padding='same', input_shape=(inputsize_x, inputsize_y, channels)))
            
            model.add(tf.keras.layers.MaxPooling2D((2, 2), strides=(2, 2)))

            # Classification Block
            model.add(tf.keras.layers.Flatten())
            #model.add(tf.keras.layers.Dense(input_shape=(1,1,inputsize_x), units=1000, use_bias = True))
            #model.add(tf.keras.layers.Dense(units=500, use_bias = True))
            units = int(os.environ.get("MLP_UNITS", 1024))
            model.add(tf.keras.layers.Dense(units=units, use_bias = True))
            model.add(tf.keras.layers.Dense(units=units, use_bias = True))
            """
            model.add(tf.keras.layers.Flatten())

            outputsize = 32
            model.add(tf.keras.layers.Dense(units=outputsize, use_bias=True))"""
        case _:
            logger.error("Layer not detected!")

    # Compile the model
    model.compile(optimizer='adam', loss='sparse_categorical_crossentropy', metrics=['accuracy'])
    logger.debug("Model compiled.")
    return model

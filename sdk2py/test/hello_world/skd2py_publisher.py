#!/usr/bin/env python3
import sys
import time
import os
sys.path.append(os.getcwd())
from sdk2py.core.channel import ChannelPublisher, ChannelSubscriber, ChannelFactoryInitialize
from sdk2py.idl.mocap import MocapMsg

########################################################################################################################
from dataclasses import dataclass
from cyclonedds.idl import IdlStruct

@dataclass
class HelloWorldMsg(IdlStruct, typename="HelloWorldMsg"):
    data: str
########################################################################################################################

ChannelFactoryInitialize()

pub = ChannelPublisher("topic", HelloWorldMsg)
pub.Init()

for i in range(30):
    msg = HelloWorldMsg("Hello world. time:" + str(time.time()))
    # msg.data = "Hello world. time:" + str(time.time())

    if pub.Write(msg, 0.5):
        print("publish success. msg:", msg)
    else:
        print("publish error.")

    time.sleep(1)

pub.Close()
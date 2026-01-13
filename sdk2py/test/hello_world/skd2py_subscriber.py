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

sub = ChannelSubscriber("topic", HelloWorldMsg)
sub.Init()

while True:
    msg = sub.Read()

    if msg is None:
        print("subscribe error.")
    else:
        print("subscribe success. msg:", msg)

pub.Close()
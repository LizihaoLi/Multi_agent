#!/usr/bin/env python3
import sys
import os
sys.path.append(os.getcwd())
from cyclonedds.domain import DomainParticipant
from cyclonedds.topic import Topic
from cyclonedds.sub import Subscriber, DataReader

########################################################################################################################
from dataclasses import dataclass
import cyclonedds.idl as idl
import cyclonedds.idl.annotations as annotations
import cyclonedds.idl.types as types

@dataclass
@annotations.final
@annotations.autoid("sequential")
class HelloWorldMsg(idl.IdlStruct, typename="HelloWorldMsg"):
    userID: types.int32
    message: types.array[types.float32, 2]
########################################################################################################################

def main():
    
    participant = DomainParticipant()
    
    topic = Topic(participant, "HelloWorldTopic", HelloWorldMsg)
    
    subscriber = Subscriber(participant)
    
    reader = DataReader(subscriber, topic)
    
    print("等待消息...")
    
    while True:
        # 等待接收样本
        samples = reader.take(10)
        for sample in samples:
            print(f"接收到: 用户ID={sample.userID}, 消息值={sample.message}")

if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("订阅者已停止")
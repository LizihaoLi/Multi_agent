#!/usr/bin/env python3
import sys
import time
import os
sys.path.append(os.getcwd())
from cyclonedds.domain import DomainParticipant
from cyclonedds.topic import Topic
from cyclonedds.pub import Publisher, DataWriter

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
    
    publisher = Publisher(participant)
    
    writer = DataWriter(publisher, topic)
    
    count = 0
    while True:
        msg = HelloWorldMsg(userID=count, message=[0.,]*2)
        print(f"发布: 用户ID={msg.userID}, 消息值={msg.message}")
        
        # 发布消息
        writer.write(msg)
        
        count += 1
        time.sleep(1)

if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("发布者已停止")
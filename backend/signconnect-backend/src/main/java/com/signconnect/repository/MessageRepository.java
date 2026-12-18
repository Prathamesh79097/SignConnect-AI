
package com.signconnect.repository;

import java.util.List;

import org.springframework.data.jpa.repository.JpaRepository;

import com.signconnect.entity.Message;

public interface MessageRepository extends JpaRepository<Message, Long> {

    List<Message> findAllByConversationIdOrderBySentAtAsc(
            Long conversationId
    );
}
